#!/usr/bin/env python3
"""Console di rete di all.llm: riceve i messaggi UDP (porta 6666) e li mostra.

Uso:
  tools/console-rete.py                      ascolta e mostra a schermo
  tools/console-rete.py --file registro.txt  salva anche su file (senza colori)
  tools/console-rete.py --pcap rete.pcap     estrae i messaggi da una cattura pcap
"""
import argparse
import re
import socket
import struct
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def from_pcap(path, port):
    """Payload UDP verso `port` contenuti in un file pcap (Ethernet)."""
    data = open(path, "rb").read()
    if len(data) < 24:
        return b""
    magic = struct.unpack("<I", data[:4])[0]
    endian = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
    out = bytearray()
    off = 24
    while off + 16 <= len(data):
        _, _, incl, _ = struct.unpack(endian + "IIII", data[off:off + 16])
        pkt = data[off + 16:off + 16 + incl]
        off += 16 + incl
        if len(pkt) < 42 or pkt[12:14] != b"\x08\x00" or pkt[23] != 17:
            continue
        ihl = (pkt[14] & 0x0F) * 4
        udp = 14 + ihl
        dport = struct.unpack(">H", pkt[udp + 2:udp + 4])[0]
        ulen = struct.unpack(">H", pkt[udp + 4:udp + 6])[0]
        if dport == port:
            out += pkt[udp + 8:udp + ulen]
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--porta", type=int, default=6666)
    ap.add_argument("--file", help="salva il testo ricevuto (senza colori)")
    ap.add_argument("--pcap", help="leggi da una cattura pcap invece che dalla rete")
    ap.add_argument("--silenzioso", action="store_true", help="non stampare a schermo")
    args = ap.parse_args()

    out = open(args.file, "a", encoding="utf-8") if args.file else None

    def emit(raw):
        text = raw.decode("utf-8", "replace")
        if not args.silenzioso:
            sys.stdout.write(text)
            sys.stdout.flush()
        if out:
            out.write(ANSI.sub("", text))
            out.flush()

    if args.pcap:
        emit(from_pcap(args.pcap, args.porta))
        return

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", args.porta))
    try:
        while True:
            data, _ = s.recvfrom(65535)
            emit(data)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
