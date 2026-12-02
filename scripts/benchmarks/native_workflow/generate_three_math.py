"""Offline arithmetic port from pinned vendored Three.js; no JS at runtime."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[3]
s=(root/'scripts/vendor/three/build/three.module.js').read_text()
def method(cls,name):
 start=s.index('\n\t'+name,s.index('class '+cls+' {'));start=s.index('{',start)+1;depth=1;i=start
 while depth:
  if s[i]=='{':depth+=1
  elif s[i]=='}':depth-=1
  i+=1
 return s[start:i-1]
def basic(x):
 return x.replace('Math.sin','fdlibm::sin').replace('Math.cos','fdlibm::cos').replace('const ','double ').replace('let ','double ').replace('Math.','std::').replace('===','==').replace('return this;','return out;')
header='''// Arithmetic port of vendored Three.js Matrix4/Quaternion (MIT).
// Generated offline by generate_three_math.py; runtime is C++ only.
// License: native/reference/Three-LICENSE.txt
#include "umr/three_math.hpp"
#include <cmath>
namespace umr::three {
'''
parts=[]
x=basic(method('Matrix4','multiplyMatrices( a, b )'));x=x.replace('double ae = a.elements;','const auto &ae = a;').replace('double be = b.elements;','const auto &be = b;').replace('double te = this.elements;','Matrix out; auto &te = out;');parts.append('Matrix multiply(const Matrix&a,const Matrix&b){'+x+'}')
x=basic(method('Matrix4','invert()'));x=x.replace('double te = this.elements,','Matrix out=input; auto &te=out; double ');x=re.sub(r'if \( det == 0 \) return this.set\([^;]+;', 'if (det == 0) return Matrix{};',x);parts.append('Matrix inverse(const Matrix&input){'+x+'}')
x=basic(method('Matrix4','determinant()'));x=x.replace('double te = this.elements;','const auto &te = input;');parts.append('double determinant(const Matrix&input){'+x+'}')
x=basic(method('Matrix4','makeRotationFromEuler( euler )'));x=x.replace('double te = this.elements;','Matrix out; auto &te=out;');x=x.replace('euler.x','angles[0]').replace('euler.y','angles[1]').replace('euler.z','angles[2]').replace('euler.order','order');x=re.sub(r"'([XYZ]+)'",r'"\1"',x);parts.append('Matrix rotation(const Vector&angles,const std::string&order){'+x+'}')
x=basic(method('Matrix4','compose( position, quaternion, scale )'));x=x.replace('double te = this.elements;','Matrix out; auto &te=out;')
for name,var,attrs in [('position','p','xyz'),('quaternion','q','xyzw'),('scale','s','xyz')]:
 for i,a in enumerate(attrs):x=x.replace(name+'._'+a,var+'['+str(i)+']').replace(name+'.'+a,var+'['+str(i)+']')
parts.append('Matrix compose(const Vector&p,const Quaternion&q,const Vector&s){'+x+'}')
x=basic(method('Quaternion','setFromRotationMatrix( m )'));x=x.replace('double te = m.elements,','Quaternion out; const auto &te=m; double ')
for i,a in enumerate('xyzw'):x=x.replace('this._'+a,'out['+str(i)+']')
x=x.replace('this._onChangeCallback();','');parts.append('Quaternion quaternion(const Matrix&m){'+x+'}')
(root/'native/src/three_math.cpp').write_text(header+'\n'.join(parts)+'\n}\n')
(root/'native/reference/Three-LICENSE.txt').write_text((root/'scripts/vendor/three/LICENSE').read_text())
