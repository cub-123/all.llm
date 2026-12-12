// Misura della potenza di calcolo (gfx803): ogni thread esegue 256 giri di
// 16 FMA indipendenti (v_mac_f32 = 2 operazioni) e scrive un risultato.
// Ingressi: s[0:1] = uscita (dati utente), s2 = gruppo, v0 = thread.
.text
  s_mov_b32 s8, s0
  s_and_b32 s9, s1, 0xffff
  s_mov_b32 s10, -1
  s_mov_b32 s11, 0x27fac
  v_cvt_f32_u32 v1, v0
  v_mov_b32 v2, v1
  v_mov_b32 v3, v1
  v_mov_b32 v4, v1
  v_mov_b32 v5, v1
  v_mov_b32 v6, v1
  v_mov_b32 v7, v1
  v_mov_b32 v8, v1
  v_mov_b32 v9, v1
  v_mov_b32 v10, v1
  v_mov_b32 v11, v1
  v_mov_b32 v12, v1
  v_mov_b32 v13, v1
  v_mov_b32 v14, v1
  v_mov_b32 v15, v1
  v_mov_b32 v16, v1
  v_mov_b32 v17, 0x3f7fbe77
  v_mov_b32 v18, 0x3a83126f
  s_movk_i32 s5, 0x100
giro:
  v_mac_f32 v1, v17, v18
  v_mac_f32 v2, v17, v18
  v_mac_f32 v3, v17, v18
  v_mac_f32 v4, v17, v18
  v_mac_f32 v5, v17, v18
  v_mac_f32 v6, v17, v18
  v_mac_f32 v7, v17, v18
  v_mac_f32 v8, v17, v18
  v_mac_f32 v9, v17, v18
  v_mac_f32 v10, v17, v18
  v_mac_f32 v11, v17, v18
  v_mac_f32 v12, v17, v18
  v_mac_f32 v13, v17, v18
  v_mac_f32 v14, v17, v18
  v_mac_f32 v15, v17, v18
  v_mac_f32 v16, v17, v18
  s_sub_u32 s5, s5, 1
  s_cmp_lg_u32 s5, 0
  s_cbranch_scc1 giro
  v_add_f32 v1, v1, v2
  v_add_f32 v1, v1, v3
  v_add_f32 v1, v1, v16
  s_lshl_b32 s6, s2, 6
  v_add_u32 v20, vcc, s6, v0
  v_lshlrev_b32 v20, 2, v20
  buffer_store_dword v1, v20, s[8:11], 0 offen
  s_waitcnt vmcnt(0)
  s_endpgm
