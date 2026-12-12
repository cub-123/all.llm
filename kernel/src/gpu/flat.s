// Prova delle istruzioni "flat" (quelle che clang usa per la memoria globale su gfx803):
// ogni thread scrive (id globale + 0x2000) all'indirizzo s[0:1] + 4 * id.
// Ingressi: s[0:1] = indirizzo (dati utente 0-1), s2 = gruppo (TGID_X), v0 = thread (64 per gruppo).
.text
  s_lshl_b32 s3, s2, 6
  v_add_u32 v1, vcc, s3, v0
  v_lshlrev_b32 v2, 2, v1
  v_mov_b32 v3, s1
  v_add_u32 v2, vcc, s0, v2
  v_addc_u32 v3, vcc, 0, v3, vcc
  v_add_u32 v4, vcc, 0x2000, v1
  flat_store_dword v[2:3], v4
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_endpgm
