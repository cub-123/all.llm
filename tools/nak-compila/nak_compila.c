/*
 * all.llm — compilatore offline dei programmi di calcolo per le GPU NVIDIA.
 *
 * Legge un compute shader SPIR-V (da GLSL con glslangValidator) e produce il codice
 * macchina SASS con il compilatore NAK di Mesa (licenza MIT), più un QMD di
 * riferimento (nak_fill_qmd) e le informazioni per il lancio. Usa le librerie di una
 * build di Mesa senza modificarla (riferimenti/mesa/build-nak): segue gli stessi
 * passaggi di NVK (vk_spirv_to_nir, nvk_preprocess_nir, nvk_lower_nir,
 * nak_compile_shader), con una differenza: niente descrittori, le "push constant"
 * diventano letture dal buffer di costanti 0 (cbuf 0), che all.llm collega al blocco
 * dei parametri; i buffer sono indirizzi a 64 bit (GL_EXT_buffer_reference).
 *
 * Uso: nak_compila programma.spv uscita [sm]   (sm 120 = Blackwell consumer, GB20x;
 *      sm 89 = Ada, AD10x)
 * Scrive uscita.bin (codice), uscita.qmd (QMD di riferimento) e uscita.txt.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "nir_spirv.h"
#include "glsl_types.h"
#include "nak.h"
#include "nv_device_info.h"

/* Tabelle che NVK fornisce a NAK (nvk_shader.c) per gli ingressi dei fragment shader:
 * nei programmi di calcolo non si usano. */
const struct nak_constant_offset_info nak_const_offsets_base;
const struct nak_constant_offset_info nak_const_offsets_turing_graphics;

static bool
lower_push_const_to_cbuf0(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *off = nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
   /* Come lower_load_intrinsic di NVK: NAK legge i cbuf con ldc_nv (indice, offset). */
   nir_def *v = nir_ldc_nv(b, intr->def.num_components, intr->def.bit_size,
                           nir_imm_int(b, 0), off,
                           .align_mul = 4, .align_offset = 0);
   nir_def_replace(&intr->def, v);
   return true;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size * (length == 3 ? 4 : length);
}

static void *
read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f) { perror(path); exit(1); }
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *buf = malloc(*size);
   if (fread(buf, 1, *size, f) != *size) { perror(path); exit(1); }
   fclose(f);
   return buf;
}

static void
write_file(const char *path, const void *data, size_t size)
{
   FILE *f = fopen(path, "wb");
   if (!f || fwrite(data, 1, size, f) != size) { perror(path); exit(1); }
   fclose(f);
}

int
main(int argc, char **argv)
{
   if (argc < 3) {
      fprintf(stderr, "uso: %s programma.spv uscita [sm]\n", argv[0]);
      return 2;
   }
   unsigned sm = argc > 3 ? atoi(argv[3]) : 120;

   /* Dispositivo: RTX 5080 Laptop (GB203, SM 12.0) o, con sm 89, RTX 4090 (AD102, Ada).
    * Le classi decidono il formato del QMD (V05 da Blackwell, V03 da Ampere ad Ada). */
   int ada = sm < 90;
   struct nv_device_info dev;
   memset(&dev, 0, sizeof(dev));
   dev.type = NV_DEVICE_TYPE_DIS;
   dev.chipset = ada ? 0x192 : 0x1b3;
   dev.sm = sm;
   dev.gpc_count = ada ? 11 : 6;
   dev.tpc_count = ada ? 64 : 25;
   dev.mp_per_tpc = 2;
   dev.max_warps_per_mp = 48;
   dev.max_blocks_per_mp = 32;
   /* Memoria condivisa per SM (init_shared_mem_sizes di Mesa): SM 12.0 come Ada. */
   static const uint16_t smem_kb[] = { 0, 8, 16, 32, 64, 100 };
   dev.sm_smem_size_count = 6;
   /* Come nouveau_device.c da Volta in poi: l'ultima dimensione della memoria condivisa. */
   dev.max_smem_per_wg_kB = 100;
   memcpy(dev.sm_smem_sizes_kB, smem_kb, sizeof(smem_kb));
   dev.cls_copy = ada ? 0xc7b5 : 0xcab5;
   dev.cls_eng2d = 0x902d;
   dev.cls_eng3d = ada ? 0xc997 : 0xce97;
   dev.cls_compute = ada ? 0xc9c0 : 0xcec0;
   dev.cls_gpfifo = ada ? 0xc56f : 0xca6f;

   glsl_type_singleton_init_or_ref();
   struct nak_compiler *nak = nak_compiler_create(&dev);
   const nir_shader_compiler_options *nir_options = nak_nir_options(nak);

   size_t spv_size;
   uint32_t *spv = read_file(argv[1], &spv_size);
   struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_64bit_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 16,
      .min_ubo_alignment = 64,
   };
   nir_shader *nir = spirv_to_nir(spv, spv_size / 4, NULL, MESA_SHADER_COMPUTE,
                                  "main", &spirv_options, nir_options);
   if (!nir) {
      fprintf(stderr, "spirv_to_nir non riuscito\n");
      return 1;
   }

   /* Come vk_spirv_to_nir. */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value, NULL);

   /* Come nvk_preprocess_nir e nvk_lower_nir (senza descrittori). */
   nak_preprocess_nir(nir, nak);
   nir_lower_compute_system_values_options csv_options = {
      .lower_local_invocation_index = true,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_const_to_cbuf0,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   /* Come NVK: le letture dai buffer readonly diventano riordinabili (ACCESS_CAN_REORDER),
    * e NAK le fa con ld.global.constant, che passano dalla cache L1. */
   nir_opt_access_options opt_access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &opt_access_options);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   nak_lower_nir_before_linking(nir, nak);
   nir->info.io_lowered = true;

   if (nir->constant_data_size > 0) {
      fprintf(stderr, "il programma usa costanti grandi (non ancora gestite)\n");
      return 1;
   }

   struct nak_shader_bin *bin = nak_compile_shader(nir, true, nak, 0, NULL, false);
   if (!bin) {
      fprintf(stderr, "errore interno di NAK\n");
      return 1;
   }

   /* all.llm non prepara ancora la memoria locale degli shader (SET_SHADER_LOCAL_MEMORY):
    * un programma che ne ha bisogno (registri riversati, array locali) andrebbe in fault. */
   if (bin->info.slm_size > 0) {
      fprintf(stderr, "il programma usa %u byte di memoria locale per thread (non ancora gestita da all.llm)\n",
              bin->info.slm_size);
      return 1;
   }

   char path[4096];
   snprintf(path, sizeof(path), "%s.bin", argv[2]);
   write_file(path, bin->code, bin->code_size);

   /* QMD di riferimento: programma all'indirizzo 0, cbuf 0 da 256 byte all'indirizzo 0,
    * griglia 1x1x1. all.llm aggiorna indirizzi e griglia al lancio. */
   struct nak_qmd_info qi;
   memset(&qi, 0, sizeof(qi));
   qi.addr = 0;
   qi.smem_size = bin->info.cs.smem_size;
   qi.global_size[0] = qi.global_size[1] = qi.global_size[2] = 1;
   qi.num_cbufs = 1;
   qi.cbufs[0].index = 0;
   qi.cbufs[0].size = 256;
   qi.cbufs[0].addr = 0;
   uint32_t qmd[NAK_MAX_QMD_DWORDS];
   memset(qmd, 0, sizeof(qmd));
   uint32_t qmd_size = nak_qmd_size_B(&dev);
   nak_fill_qmd(&dev, &bin->info, &qi, qmd, qmd_size);
   snprintf(path, sizeof(path), "%s.qmd", argv[2]);
   write_file(path, qmd, qmd_size);

   /* Bit dell'indirizzo del programma: differenza fra due QMD. */
   uint32_t qmd2[NAK_MAX_QMD_DWORDS];
   memset(qmd2, 0, sizeof(qmd2));
   qi.addr = 0xfffffffff00ull;
   nak_fill_qmd(&dev, &bin->info, &qi, qmd2, qmd_size);

   struct nak_qmd_dispatch_size_layout ds = nak_get_qmd_dispatch_size_layout(&dev);
   struct nak_qmd_cbuf_desc_layout cb = nak_get_qmd_cbuf_desc_layout(&dev, 0);

   snprintf(path, sizeof(path), "%s.txt", argv[2]);
   FILE *f = fopen(path, "w");
   fprintf(f, "sm %u\ncodice %u byte\nregistri %u\nbarriere %u\nistruzioni %u\n",
           bin->info.sm, bin->code_size, bin->info.num_gprs,
           bin->info.num_control_barriers, bin->info.num_instrs);
   fprintf(f, "memoria locale %u\nmemoria condivisa %u\ncrs %u\nlocale %u %u %u\n",
           bin->info.slm_size, bin->info.cs.smem_size, bin->info.crs_size,
           bin->info.cs.local_size[0], bin->info.cs.local_size[1], bin->info.cs.local_size[2]);
   fprintf(f, "qmd %u byte\n", qmd_size);
   fprintf(f, "griglia x %u-%u y %u-%u z %u-%u\n", ds.x_start, ds.x_end, ds.y_start,
           ds.y_end, ds.z_start, ds.z_end);
   fprintf(f, "cbuf0 spostamento %u basso %u-%u alto %u-%u\n", cb.addr_shift,
           cb.addr_lo_start, cb.addr_lo_end, cb.addr_hi_start, cb.addr_hi_end);
   fprintf(f, "indirizzo del programma, bit che cambiano:");
   for (unsigned i = 0; i < qmd_size * 8; i++) {
      if (((qmd[i / 32] ^ qmd2[i / 32]) >> (i % 32)) & 1)
         fprintf(f, " %u", i);
   }
   fprintf(f, "\n\n%s", bin->asm_str ? bin->asm_str : "");
   fclose(f);

   printf("%s: %u byte di codice, %u registri, QMD %u byte\n", argv[2],
          bin->code_size, bin->info.num_gprs, qmd_size);
   nak_shader_bin_destroy(bin);
   ralloc_free(nir);
   nak_compiler_destroy(nak);
   glsl_type_singleton_decref();
   return 0;
}
