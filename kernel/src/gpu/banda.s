// Misura della banda della VRAM (gfx803): ogni gruppo da 64 thread legge 4 KiB
// consecutivi (4 letture da 16 byte per thread, accessi contigui) e scrive la
// somma di ogni thread. Ingressi: s[0:1] = sorgente, s[2:3] = uscita (dati utente),
// s4 = numero del gruppo, v0 = numero del thread.
.text
  s_mov_b32 s8, s0
  s_and_b32 s9, s1, 0xffff
  s_mov_b32 s10, -1
  s_mov_b32 s11, 0x27fac
  s_mov_b32 s12, s2
  s_and_b32 s13, s3, 0xffff
  s_mov_b32 s14, -1
  s_mov_b32 s15, 0x27fac
  s_lshl_b32 s5, s4, 12
  v_lshlrev_b32 v1, 4, v0
  v_add_u32 v1, vcc, s5, v1
  buffer_load_dwordx4 v[4:7], v1, s[8:11], 0 offen offset:0
  buffer_load_dwordx4 v[8:11], v1, s[8:11], 0 offen offset:1024
  buffer_load_dwordx4 v[12:15], v1, s[8:11], 0 offen offset:2048
  buffer_load_dwordx4 v[16:19], v1, s[8:11], 0 offen offset:3072
  s_waitcnt vmcnt(0)
  v_add_u32 v4, vcc, v4, v5
  v_add_u32 v4, vcc, v4, v6
  v_add_u32 v4, vcc, v4, v7
  v_add_u32 v4, vcc, v4, v8
  v_add_u32 v4, vcc, v4, v9
  v_add_u32 v4, vcc, v4, v10
  v_add_u32 v4, vcc, v4, v11
  v_add_u32 v4, vcc, v4, v12
  v_add_u32 v4, vcc, v4, v13
  v_add_u32 v4, vcc, v4, v14
  v_add_u32 v4, vcc, v4, v15
  v_add_u32 v4, vcc, v4, v16
  v_add_u32 v4, vcc, v4, v17
  v_add_u32 v4, vcc, v4, v18
  v_add_u32 v4, vcc, v4, v19
  s_lshl_b32 s6, s4, 6
  v_add_u32 v2, vcc, s6, v0
  v_lshlrev_b32 v2, 2, v2
  buffer_store_dword v4, v2, s[12:15], 0 offen
  s_waitcnt vmcnt(0)
  s_endpgm
