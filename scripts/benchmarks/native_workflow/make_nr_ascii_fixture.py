"""Offline binary-to-text FBX fixture generator; never a production prerequisite."""
import struct,sys,zlib
from pathlib import Path
raw=Path(sys.argv[1]).read_bytes();version=struct.unpack_from('<I',raw,23)[0];offset=27

def take(fmt):
 global offset
 result=struct.unpack_from('<'+fmt,raw,offset);offset+=struct.calcsize('<'+fmt);return result[0] if len(result)==1 else result

def blob(n):
 global offset
 value=raw[offset:offset+n];offset+=n;return value

def prop():
 t=chr(take('B'))
 if t in 'YCILFD':return t,take(dict(Y='h',C='B',I='i',L='q',F='f',D='d')[t])
 if t in 'SR':return t,blob(take('I'))
 n,encoding,size=take('III');data=blob(size)
 if encoding:data=zlib.decompress(data)
 return t,list(struct.unpack('<'+str(n)+dict(f='f',d='d',i='i',l='q',b='B',c='B')[t],data))

def node():
 global offset
 end,count,length=take('QQQ' if version>=7500 else 'III');n=take('B')
 if not end:return None
 name=blob(n).decode();props=[prop() for _ in range(count)];children=[]
 while offset<end:
  child=node()
  if child is None:break
  children.append(child)
 assert offset==end
 return name,props,children
nodes=[]
while offset+25<len(raw):
 n=node()
 if n is None:break
 nodes.append(n)

def value(t,v):
 if t=='S':return '"'+v.decode('utf8').replace('"','\\"')+'"'
 return repr(v)

def emit(n,indent=0):
 name,props,children=n;prefix='\t'*indent
 if indent==0 and not children:return ''
 if any(t=='R' for t,v in props):return ''
 if len(props)==1 and props[0][0] in 'fdilbc':
  t,values=props[0];return prefix+name+': *'+str(len(values))+' {\n'+prefix+'\ta: '+','.join(map(repr,values))+'\n'+prefix+'}\n'
 adjusted=[]
 for i,(t,v) in enumerate(props):
  if t=='S' and b'\0\1' in v:
   label,kind=v.split(b'\0\1',1);v=kind+b'::'+label
  adjusted.append(value(t,v))
 text=prefix+name+': '+','.join(adjusted)
 if children:text+=' {\n'+''.join(emit(child,indent+1) for child in children)+prefix+'}'
 return text+'\n'
Path(sys.argv[2]).write_text(';' * 1024 + '\n; FBX 7.5.0 project file\n'+''.join(emit(n) for n in nodes))
# Optional independently serialized binary fixture for 32/64-bit node headers
# and compressed/uncompressed array coverage. Original footer metadata is unused.
if len(sys.argv)>3:
 binary_version=int(sys.argv[3]);compressed=len(sys.argv)>4 and sys.argv[4]=='compressed'
 def encode_property(t,v):
  if t in 'YCILFD':return t.encode()+struct.pack('<'+dict(Y='h',C='B',I='i',L='q',F='f',D='d')[t],v)
  if t in 'SR':return t.encode()+struct.pack('<I',len(v))+v
  payload=struct.pack('<'+str(len(v))+dict(f='f',d='d',i='i',l='q',b='B',c='B')[t],*v)
  if compressed:payload=zlib.compress(payload)
  return t.encode()+struct.pack('<III',len(v),int(compressed),len(payload))+payload
 header_size=25 if binary_version>=7500 else 13
 def encode_node(n,start):
  name,props,children=n;name=name.encode();properties=b''.join(encode_property(t,v) for t,v in props)
  prefix=header_size+len(name)+len(properties);body=b''
  for child in children:body+=encode_node(child,start+prefix+len(body))
  if children:body+=bytes(header_size)
  end=start+prefix+len(body)
  return struct.pack('<'+('QQQ' if binary_version>=7500 else 'III')+'B',end,len(props),len(properties),len(name))+name+properties+body
 data=raw[:23]+struct.pack('<I',binary_version)
 for n in nodes:data+=encode_node(n,len(data))
 data+=bytes(header_size)+bytes(160)
 Path(sys.argv[2]).write_bytes(data)
