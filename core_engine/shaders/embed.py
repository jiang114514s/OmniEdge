from pathlib import Path
import struct
base=Path(__file__).resolve().parent
out=['// Generated from validated SPIR-V by shaders/embed.py']
for q in (4,8):
    data=(base/f'q{q}_0_matvec.spv').read_bytes()
    words=struct.unpack('<%dI'%(len(data)//4),data)
    if words[0]!=0x07230203: raise ValueError('invalid SPIR-V')
    out.append(f'static constexpr uint32_t spv{q}[]={{')
    for i in range(0,len(words),8): out.append(','.join(hex(w) for w in words[i:i+8])+',')
    out.append('};')
(base.parent/'src'/'omni_spv.inc').write_text('\n'.join(out)+'\n')
