// Programma di prova per GCN 4 (gfx803): ogni thread scrive (id globale + 0x1000)
// nel buffer di uscita. Ingressi: s[0:1] = indirizzo del buffer (dati utente 0-1),
// s2 = numero del gruppo (TGID_X), v0 = numero del thread nel gruppo (64 per gruppo).
// Assemblato con: llvm-mc -triple=amdgcn -mcpu=gfx803 (vedi tools/gpu-programmi.sh).
.text
  s_mov_b32 s4, s0                 // descrittore del buffer: base (bassa)
  s_and_b32 s5, s1, 0xffff         // base (alta, 16 bit), passo 0
  s_mov_b32 s6, -1                 // numero di elementi: illimitato
  s_mov_b32 s7, 0x27fac            // selettori XYZW, formato 32 bit
  s_lshl_b32 s3, s2, 6             // primo thread del gruppo = gruppo * 64
  v_add_u32 v1, vcc, s3, v0        // id globale
  v_lshlrev_b32 v2, 2, v1          // offset in byte
  v_add_u32 v3, vcc, 0x1000, v1    // valore
  buffer_store_dword v3, v2, s[4:7], 0 offen
  s_waitcnt vmcnt(0)
  s_endpgm
