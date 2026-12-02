"""Messagepack/Zstd wire compatibility with the installed pinned Viser 1.1.1."""
import json,sys,struct,subprocess,random
from pathlib import Path
import msgspec,zstandard
binary,out=map(Path,sys.argv[1:]);binary=binary.resolve();out.mkdir(parents=True,exist_ok=False)
values=[None,False,True,*[x for n in (5,7,8,15,16,31,32,63) for x in (-(2**n)-1,-2**n,-(2**n)+1,2**n-1,2**n,2**n+1)],2**64-1,0.,-0.,1.23456789012345,'中文🙂',*[('x'*n) for n in (0,31,32,255,256,65535,65536)],*[list(range(n)) for n in (0,15,16,256)],dict(type='ViewerCameraMessage',wxyz=[1.,0.,0.,0.],position=[0.,2.,3.],fov=1.2,aspect=1.5,look_at=[0.,0.,0.],up_direction=[0.,0.,1.])]
values=[v for v in values if not (type(v) is int and v<-(2**63))]
reports=[]
for i,value in enumerate(values):
 request=out/f'{i}.json';encoded=out/f'{i}.msgpack';decoded=out/f'{i}_decoded.json';request.write_text(json.dumps(value,ensure_ascii=False));subprocess.run([str(binary),'encode',str(request),str(encoded)],check=True)
 expected=msgspec.msgpack.encode(value);assert encoded.read_bytes()==expected,(i,value)
 subprocess.run([str(binary),'decode',str(encoded),str(decoded)],check=True);result=json.loads(decoded.read_text());assert result['value']==value and not result['buffers']
reports.append(dict(metadata_cases=len(values),encoded_bytes_exact=True,roundtrip_exact=True))
for i,buffers in enumerate([[],[[]],[[1]],[[1,2,3],[4]*16,[],[9]*7],[list(range(256))]*3]):
 request=dict(messages=[dict(type='SetPositionMessage',name='/world/body',position=[1.,2.,3.])],timestamp=12.5,buffers=buffers)
 path=out/f'window{i}.json';path.write_text(json.dumps(request));dest=out/f'window{i}.bin';subprocess.run([str(binary),'window',str(path),str(dest)],check=True)
 data=dest.read_bytes();size,compressed=struct.unpack('<QQ',data[:16]);inner=zstandard.ZstdDecompressor().decompress(data[16:16+compressed]);expected=dict(messages=request['messages'],timestampSec=12.5,binaryBufferLengths=[len(b) for b in buffers]);assert len(inner)==size and inner==msgspec.msgpack.encode(expected)
 offset=16+compressed
 for b in buffers:
  padding=(-offset)%8;assert data[offset:offset+padding]==b'\0'*padding;offset+=padding;assert data[offset:offset+len(b)]==bytes(b);offset+=len(b)
 assert offset==len(data)
 reports.append(dict(window=i,metadata_bytes_exact=True,binary_buffers_and_alignment_exact=True))
for i,value in enumerate([b'',b'abc',dict(type='GetRenderResponseMessage',payload=bytes(range(256))) ]):
 path=out/f'binary{i}.msgpack';path.write_bytes(msgspec.msgpack.encode(value));dest=out/f'binary{i}.json';subprocess.run([str(binary),'decode',str(path),str(dest)],check=True);actual=json.loads(dest.read_text());b=value if isinstance(value,bytes) else value['payload'];assert actual['buffers']==[list(b)]
reports.append(dict(incoming_binary_cases=3,exact=True))
# Reject truncated strings, arrays, maps, integers and trailing bytes.
for i,raw in enumerate([b'',b'\xd9',b'\xd9\x04x',b'\xdc\x01\x00',b'\xde\x00\x02\xa1x',b'\xcf\x00',b'\xc0\xc0',b'\xc1',b'\xa1\xff',b'\xa2\xc0\x80',b'\xa3\xed\xa0\x80']):
 path=out/f'bad{i}.bin';path.write_bytes(raw);dest=out/f'bad{i}.json';result=subprocess.run([str(binary),'decode',str(path),str(dest)],capture_output=True);assert result.returncode==1,(raw,result.stderr)
reports.append(dict(malformed_cases=11,rejected=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
