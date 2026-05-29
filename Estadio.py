import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import math, ctypes, sys

# --- SHADERS Y FUNCIONES MATEMÁTICAS ---
VERT = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec3 aNorm;
out vec2 vUV; out vec3 vFP; out vec3 vN;
uniform mat4 model, view, projection;
void main(){
    vFP=vec3(model*vec4(aPos,1.0));
    vN=mat3(transpose(inverse(model)))*aNorm;
    vUV=aUV;
    gl_Position=projection*view*model*vec4(aPos,1.0);
}
"""

FRAG = """
#version 330 core
in vec2 vUV; in vec3 vFP; in vec3 vN;
out vec4 FC;
uniform sampler2D tex;
uniform vec3 lPos,lCol,vPos,sCol;
uniform float amb;
uniform bool useTex;
uniform bool isNet;

void main(){
    vec3 base = useTex ? texture(tex,vUV).rgb : sCol;
    
    // Descartar píxeles oscuros si es una red (efecto de malla perforada)
    if (isNet && base.r < 0.5) {
        discard;
    }

    vec3 n=normalize(vN);
    // Sol direccional simulado
    vec3 ld=normalize(vec3(0.5, 1.0, 0.3)); 
    vec3 diff=max(dot(n,ld),0.0)*lCol;
    vec3 vd=normalize(vPos-vFP);
    
    // Brillo especular suave
    vec3 spec=pow(max(dot(vd,reflect(-ld,n)),0.0), 16.0) * 0.1 * lCol;
    
    // Luz ambiental tipo cielo
    vec3 ambient = amb * vec3(0.8, 0.9, 1.0) * lCol;
    
    FC = vec4((ambient + diff + spec) * base, 1.0);
}
"""

SKYV="""
#version 330 core
layout(location=0) in vec3 p;
out vec3 vP;
uniform mat4 view,proj;
void main(){
    vP=p;
    vec4 q=proj*view*vec4(p,1.0);
    gl_Position=q.xyww;
}
"""

SKYF="""
#version 330 core
in vec3 vP; out vec4 FC;
uniform vec3 top,bot;
uniform float tim;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}
float noise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i + vec2(0.0,0.0)), hash(i + vec2(1.0,0.0)), u.x),
               mix(hash(i + vec2(0.0,1.0)), hash(i + vec2(1.0,1.0)), u.x), u.y);
}
float fbm(vec2 p) {
    float f = 0.0;
    f += 0.5000 * noise(p); p *= 2.02;
    f += 0.2500 * noise(p); p *= 2.03;
    f += 0.1250 * noise(p); p *= 2.01;
    f += 0.0625 * noise(p);
    return f;
}

void main(){
    float t = clamp((vP.y + 1.0) * 0.5, 0.0, 1.0);
    vec3 skyCol = mix(bot, top, t);
    vec2 cloudUV = vP.xz / (vP.y + 0.1); 
    
    float cloudDensity = fbm(cloudUV * 2.5 + tim * 0.02);
    float cloudLight = fbm(cloudUV * 2.5 + tim * 0.02 + vec2(0.08, 0.05));
    
    cloudDensity = smoothstep(0.45, 0.8, cloudDensity); 
    float relief = clamp((cloudDensity - cloudLight) * 3.0 + 0.6, 0.2, 1.0);
    vec3 cloudCol = mix(vec3(0.45, 0.50, 0.60), vec3(1.0, 1.0, 1.0), relief);
    
    float horizonFade = clamp(vP.y * 3.0, 0.0, 1.0);
    vec3 finalCol = mix(skyCol, cloudCol, cloudDensity * horizonFade);
    FC = vec4(finalCol, 1.0);
}
"""

UIV = """
#version 330 core
layout(location=0) in vec2 aPos;
void main(){
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

UIF = """
#version 330 core
out vec4 FC;
uniform vec3 uCol;
void main(){
    FC = vec4(uCol, 1.0);
}
"""

def persp(fov,asp,n,f):
    t=1/math.tan(math.radians(fov)/2); nf=1/(n-f)
    m=np.zeros((4,4),dtype=np.float32)
    m[0,0]=t/asp;m[1,1]=t;m[2,2]=(f+n)*nf;m[2,3]=2*f*n*nf;m[3,2]=-1
    return m

def lookat(eye,ctr,up):
    f=ctr-eye; f/=np.linalg.norm(f)
    r=np.cross(f,up); r/=np.linalg.norm(r)
    u=np.cross(r,f)
    m=np.eye(4,dtype=np.float32)
    m[0,:3]=r;  m[0,3]=-float(r@eye)
    m[1,:3]=u;  m[1,3]=-float(u@eye)
    m[2,:3]=-f; m[2,3]= float(f@eye)
    return m

def umat(p,name,m):
    glUniformMatrix4fv(glGetUniformLocation(p,name),1,GL_FALSE,m.T.flatten())

def _up(data,w,h):
    tid=int(glGenTextures(1))
    glBindTexture(GL_TEXTURE_2D,tid)
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,w,h,0,GL_RGB,GL_UNSIGNED_BYTE,data)
    glGenerateMipmap(GL_TEXTURE_2D)
    return tid

# --- GENERADORES DE TEXTURAS ---
def mk_grass():
    rng=np.random.default_rng(1); d=np.zeros((256,256,3),dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            stripe = (y // 32) % 2
            g = 120 if stripe == 0 else 90
            n = int(rng.integers(-5,5))
            d[y,x] = [15+n, g+n, 15+n]
    return _up(d.tobytes(),256,256)

def mk_gout():
    rng=np.random.default_rng(2); d=np.zeros((256,256,3),dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            n=int(rng.integers(-6,6)); d[y,x]=[14+n,72+n,11+n]
    return _up(d.tobytes(),256,256)

def mk_conc():
    rng=np.random.default_rng(3); d=np.zeros((128,128,3),dtype=np.uint8)
    for y in range(128):
        for x in range(128):
            v=138+int(rng.integers(-10,10)); d[y,x]=[v,v,v]
    return _up(d.tobytes(),128,128)

def mk_red():
    rng=np.random.default_rng(4); d=np.zeros((128,128,3),dtype=np.uint8)
    for y in range(128):
        for x in range(128):
            n=int(rng.integers(-5,5)); b=(y//18)%3
            if b==1: d[y,x]=[16+n,16+n,16+n]
            else:    d[y,x]=[192+n,16+n,16+n]
    return _up(d.tobytes(),128,128)

def mk_seat(r,g,b):
    rng=np.random.default_rng(5); d=np.zeros((32,32,3),dtype=np.uint8)
    for y in range(32):
        for x in range(32):
            n=int(rng.integers(-4,4))
            d[y,x]=[min(255,r+n),min(255,g+n),min(255,b+n)]
    return _up(d.tobytes(),32,32)

def mk_track():
    rng=np.random.default_rng(6); d=np.zeros((64,64,3),dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            n=int(rng.integers(-5,5)); d[y,x]=[170+n,33+n,14+n]
    return _up(d.tobytes(),64,64)

def mk_asp():
    rng=np.random.default_rng(7); d=np.zeros((64,64,3),dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            v=50+int(rng.integers(-5,5)); d[y,x]=[v,v,v]
    return _up(d.tobytes(),64,64)

def mk_net():
    d = np.zeros((64,64,3), dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            if y % 8 < 2 or x % 8 < 2: 
                d[y,x] = [240, 240, 240]
            else: 
                d[y,x] = [10, 10, 10]
    return _up(d.tobytes(), 64, 64)

# Nueva textura para las vallas publicitarias
def mk_ad():
    d = np.zeros((64, 256, 3), dtype=np.uint8)
    for y in range(64):
        for x in range(256):
            block = (x // 32) % 4
            if block == 0: d[y,x] = [200, 30, 30]     # Rojo
            elif block == 1: d[y,x] = [220, 220, 220] # Blanco
            elif block == 2: d[y,x] = [20, 50, 150]   # Azul
            else: d[y,x] = [220, 220, 220]            # Blanco
            
            # Borde negro para darle forma al panel
            if y < 4 or y > 60: d[y,x] = [20, 20, 20]
    return _up(d.tobytes(), 256, 64)

# --- GEOMETRÍA ---
def _vao(V):
    arr=np.array(V,dtype=np.float32)
    vao=int(glGenVertexArrays(1)); vbo=glGenBuffers(1)
    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER,vbo)
    glBufferData(GL_ARRAY_BUFFER,arr.nbytes,arr,GL_STATIC_DRAW)
    s=32
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,s,ctypes.c_void_p(0));  glEnableVertexAttribArray(0)
    glVertexAttribPointer(1,2,GL_FLOAT,GL_FALSE,s,ctypes.c_void_p(12)); glEnableVertexAttribArray(1)
    glVertexAttribPointer(2,3,GL_FLOAT,GL_FALSE,s,ctypes.c_void_p(20)); glEnableVertexAttribArray(2)
    glBindVertexArray(0)
    return vao, len(arr)//8

def qv(p0,p1,p2,p3,u0,u1,u2,u3,nx,ny,nz):
    def v(p,u): return[*p,*u,nx,ny,nz]
    return[*v(p0,u0),*v(p1,u1),*v(p2,u2),*v(p0,u0),*v(p2,u2),*v(p3,u3)]

def plane(x1,z1,x2,z2,y=0.0,tx=1.0,ty=1.0):
    return _vao(qv([x1,y,z2],[x2,y,z2],[x2,y,z1],[x1,y,z1],
                   [0,0],[tx,0],[tx,ty],[0,ty],0,1,0))

def box(x1,y1,z1,x2,y2,z2,tx=1.0,ty=1.0):
    V=[]
    def face(p0,p1,p2,p3,nx,ny,nz):
        V.extend(qv(p0,p1,p2,p3,[0,ty],[tx,ty],[tx,0],[0,0],nx,ny,nz))
    face([x1,y1,z1],[x2,y1,z1],[x2,y1,z2],[x1,y1,z2],0,-1,0)
    face([x1,y2,z2],[x2,y2,z2],[x2,y2,z1],[x1,y2,z1],0, 1,0)
    face([x1,y1,z1],[x2,y1,z1],[x2,y2,z1],[x1,y2,z1],0, 0,-1)
    face([x2,y1,z2],[x1,y1,z2],[x1,y2,z2],[x2,y2,z2],0, 0, 1)
    face([x1,y1,z2],[x1,y1,z1],[x1,y2,z1],[x1,y2,z2],-1,0, 0)
    face([x2,y1,z1],[x2,y1,z2],[x2,y2,z2],[x2,y2,z1], 1, 0,0)
    return _vao(V)

def cyl(cx,cz,r,y0,y1,segs=16):
    V=[]
    for i in range(segs):
        a0=2*math.pi*i/segs; a1=2*math.pi*(i+1)/segs
        x0=cx+r*math.cos(a0); z0=cz+r*math.sin(a0)
        x1=cx+r*math.cos(a1); z1=cz+r*math.sin(a1)
        u0=i/segs; u1=(i+1)/segs
        nx0=math.cos(a0); nz0=math.sin(a0)
        nx1=math.cos(a1); nz1=math.sin(a1)
        V+=[x0,y0,z0,u0,0,nx0,0,nz0, x1,y0,z1,u1,0,nx1,0,nz1,
            x1,y1,z1,u1,1,nx1,0,nz1, x0,y0,z0,u0,0,nx0,0,nz0,
            x1,y1,z1,u1,1,nx1,0,nz1, x0,y1,z0,u0,1,nx0,0,nz0]
    return _vao(V)

def sky_geo():
    v=np.array([-1,-1,-1,1,-1,-1,1,1,-1,-1,1,-1,
                -1,-1,1,1,-1,1,1,1,1,-1,1,1],dtype=np.float32)
    i=np.array([0,1,2,2,3,0,4,5,6,6,7,4,
                0,4,7,7,3,0,1,5,6,6,2,1,
                3,2,6,6,7,3,0,1,5,5,4,0],dtype=np.uint32)
    vao=int(glGenVertexArrays(1)); vbo=glGenBuffers(1); ebo=glGenBuffers(1)
    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER,vbo);         glBufferData(GL_ARRAY_BUFFER,v.nbytes,v,GL_STATIC_DRAW)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,ebo); glBufferData(GL_ELEMENT_ARRAY_BUFFER,i.nbytes,i,GL_STATIC_DRAW)
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,12,ctypes.c_void_p(0)); glEnableVertexAttribArray(0)
    glBindVertexArray(0)
    return vao,len(i)

def ui_geo():
    v_box = np.array([
        -0.15, -0.1,  0.15, -0.1,  0.15,  0.1,
        -0.15, -0.1,  0.15,  0.1, -0.15,  0.1
    ], dtype=np.float32)
    
    v_x = np.array([
        -0.06, -0.05,  0.04,  0.05,  0.06,  0.05,
        -0.06, -0.05,  0.06,  0.05, -0.04, -0.05,
        
        -0.06,  0.05,  0.06, -0.05,  0.04, -0.05,
        -0.06,  0.05,  0.04, -0.05, -0.04,  0.05
    ], dtype=np.float32)
    
    def _g(arr):
        vao = int(glGenVertexArrays(1)); vbo = glGenBuffers(1)
        glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glBindVertexArray(0)
        return vao, len(arr)//2

    return _g(v_box), _g(v_x)

# --- CONSTRUCCIÓN DE OBJETOS COMPLEJOS ---
def build_logo(SC, ox=0.0, oz=70.0, y=0.05):
    segs=60; R=13.0; R2=11.5
    V=[]
    for i in range(segs):
        a0=2*math.pi*i/segs; a1=2*math.pi*(i+1)/segs
        po0=[ox+R*math.cos(a0),y,oz+R*math.sin(a0)]
        po1=[ox+R*math.cos(a1),y,oz+R*math.sin(a1)]
        pi0=[ox+R2*math.cos(a0),y,oz+R2*math.sin(a0)]
        pi1=[ox+R2*math.cos(a1),y,oz+R2*math.sin(a1)]
        V+=qv(pi0,po0,po1,pi1,[0,0],[1,0],[1,1],[0,1],0,1,0)
    SC.append((*_vao(V),None,False,[0.10,0.10,0.55]))
    V2=[]
    for i in range(segs):
        a0=2*math.pi*i/segs; a1=2*math.pi*(i+1)/segs
        x0=ox+R2*math.cos(a0); z0=oz+R2*math.sin(a0)
        x1=ox+R2*math.cos(a1); z1=oz+R2*math.sin(a1)
        u0=(math.cos(a0)+1)/2; v0=(math.sin(a0)+1)/2
        u1=(math.cos(a1)+1)/2; v1=(math.sin(a1)+1)/2
        V2+=[ox,y,oz,0.5,0.5,0,1,0,x0,y,z0,u0,v0,0,1,0,x1,y,z1,u1,v1,0,1,0]
    SC.append((*_vao(V2),None,False,[0.88,0.05,0.05]))
    yy=y+0.02
    V3=[]
    for i in range(segs):
        a0=2*math.pi*i/segs; a1=2*math.pi*(i+1)/segs
        rx=5.5; rz=3.0
        x0=ox+rx*math.cos(a0)-1; z0=oz+rz*math.sin(a0)
        x1=ox+rx*math.cos(a1)-1; z1=oz+rz*math.sin(a1)
        u0=(math.cos(a0)+1)/2; v0=(math.sin(a0)+1)/2
        u1=(math.cos(a1)+1)/2; v1=(math.sin(a1)+1)/2
        V3+=[ox-1,yy,oz,0.5,0.5,0,1,0,x0,yy,z0,u0,v0,0,1,0,x1,yy,z1,u1,v1,0,1,0]
    SC.append((*_vao(V3),None,False,[0.95,0.06,0.06]))
    SC.append((*plane(ox-1,oz-8,ox+3,oz-5,yy),None,False,[0.95,0.06,0.06]))
    SC.append((*plane(ox+4,oz-2,ox+9,oz+2,yy),None,False,[0.95,0.06,0.06]))
    bx=ox+4; bz=oz-5; br=2.0
    V4=[]
    for i in range(segs):
        a0=2*math.pi*i/segs; a1=2*math.pi*(i+1)/segs
        x0=bx+br*math.cos(a0); z0=bz+br*math.sin(a0)
        x1=bx+br*math.cos(a1); z1=bz+br*math.sin(a1)
        u0=(math.cos(a0)+1)/2; v0=(math.sin(a0)+1)/2
        u1=(math.cos(a1)+1)/2; v1=(math.sin(a1)+1)/2
        V4+=[bx,yy,bz,0.5,0.5,0,1,0,x0,yy,z0,u0,v0,0,1,0,x1,yy,z1,u1,v1,0,1,0]
    SC.append((*_vao(V4),None,False,[0.95,0.95,0.95]))
    for dx,dz in [(0.8,-0.8),(-0.5,0.5),(0.2,1.2),(-0.9,0),(0.7,0.6)]:
        SC.append((*plane(bx+dx-0.35,bz+dz-0.35,bx+dx+0.35,bz+dz+0.35,yy+0.01),None,False,[0.05,0.05,0.05]))
    SC.append((*plane(ox-3,oz+7.5,ox+3,oz+10,yy),None,False,[1,1,1]))
    SC.append((*plane(ox-4,oz-10,ox+4,oz-7.5,yy),None,False,[1,1,1]))
    for ang in range(0,360,30):
        a=math.radians(ang); sx=ox+12.8*math.cos(a); sz=oz+12.8*math.sin(a)
        SC.append((*plane(sx-0.4,sz-0.4,sx+0.4,sz+0.4,y+0.01),None,False,[1,1,1]))

def build_entrada(SC):
    # --- ESTRUCTURA CENTRAL ROJA ---
    SC.append((*box(-9.5, 0, 83, 9.5, 18, 94), None, False, [0.75, 0.15, 0.15]))
    SC.append((*box(-6.0, 0, 94, 6.0, 14, 95.5), None, False, [0.75, 0.15, 0.15]))
    
    # --- MUROS LATERALES EXTERIORES ---
    SC.append((*box(-35, 0, 83, -24.5, 12, 94), None, False, [0.75, 0.15, 0.15]))
    SC.append((*box( 24.5, 0, 83, 35, 12, 94), None, False, [0.75, 0.15, 0.15]))
    
    # --- MARQUESINAS Y COLUMNAS DE LA FACHADA ---
    SC.append((*box(-24.5, 12, 85, -9.5, 14, 94.5), None, False, [0.9, 0.9, 0.9]))
    SC.append((*box( 9.5, 12, 85,  24.5, 14, 94.5), None, False, [0.9, 0.9, 0.9]))
    for cx in [-24, -10, 10, 24]:
        w = 1.0
        SC.append((*box(cx-w/2, 0, 93, cx+w/2, 12, 94.5), None, False, [0.6, 0.6, 0.6]))
        
    for yb in [4, 8]:
        SC.append((*box(-35, yb, 94.0, -24.5, yb+0.4, 94.2), None, False, [0.9, 0.9, 0.9]))
        SC.append((*box( 24.5, yb, 94.0, 35, yb+0.4, 94.2), None, False, [0.9, 0.9, 0.9]))

    # --- GENERADOR DE CABEZAS DE TIBURÓN ---
    def build_shark_head(cx, cz):
        skin = [0.45, 0.50, 0.55] 
        mouth_inside = [0.4, 0.05, 0.05] 
        teeth_col = [0.95, 0.95, 0.95] 
        segs = 18; R_out = 7.5; R_in = 5.5; y_base = 0.0
        V_front = []; V_top = []; V_inside = []; V_teeth = []
        
        for i in range(segs):
            ang0 = math.pi * i / segs
            ang1 = math.pi * (i+1) / segs
            
            xo0 = cx + R_out * math.cos(ang0); yo0 = y_base + R_out * math.sin(ang0) * 1.6
            xo1 = cx + R_out * math.cos(ang1); yo1 = y_base + R_out * math.sin(ang1) * 1.6
            xi0 = cx + R_in * math.cos(ang0); yi0 = y_base + R_in * math.sin(ang0) * 1.3
            xi1 = cx + R_in * math.cos(ang1); yi1 = y_base + R_in * math.sin(ang1) * 1.3
            
            V_front.extend(qv([xi0, yi0, cz+6], [xi1, yi1, cz+6], [xo1, yo1, cz+6], [xo0, yo0, cz+6], [0,0],[1,0],[1,1],[0,1], 0,0,1))
            V_top.extend(qv([xo0, yo0, cz+6], [xo1, yo1, cz+6], [xo1, yo1, cz-8], [xo0, yo0, cz-8], [0,0],[1,0],[1,1],[0,1], math.cos(ang0), math.sin(ang0), 0))
            V_inside.extend(qv([xi1, yi1, cz+6], [xi0, yi0, cz+6], [xi0, yi0, cz-8], [xi1, yi1, cz-8], [0,0],[1,0],[1,1],[0,1], -math.cos(ang0), -math.sin(ang0), 0))
            
            if 2 <= i <= segs-3:
                tmx = (xi0 + xi1) / 2
                tmy = (yi0 + yi1) / 2 - 2.0 
                V_teeth.extend(qv([xi0, yi0, cz+5.8], [xi1, yi1, cz+5.8], [tmx, tmy, cz+5.5], [tmx, tmy, cz+5.5], [0,0],[1,0],[0.5,1],[0.5,1], 0,0,1))

        for i in range(2, segs-2):
            ang0 = math.pi * i / segs; ang1 = math.pi * (i+1) / segs
            xi0 = cx + R_in * math.cos(ang0); xi1 = cx + R_in * math.cos(ang1)
            tmx = (xi0 + xi1) / 2; tmy = 1.8 
            V_teeth.extend(qv([xi1, 0.2, cz+5.8], [xi0, 0.2, cz+5.8], [tmx, tmy, cz+5.5], [tmx, tmy, cz+5.5], [0,0],[1,0],[0.5,1],[0.5,1], 0,0,1))

        SC.append((*_vao(V_front), None, False, skin))
        SC.append((*_vao(V_top), None, False, skin))
        SC.append((*_vao(V_inside), None, False, mouth_inside))
        SC.append((*_vao(V_teeth), None, False, teeth_col))
        
        # --- OJOS ---
        eye_y = y_base + R_out * 1.1; eye_x_off = R_out * 0.7
        SC.append((*box(cx-eye_x_off-0.8, eye_y, cz+4.5, cx-eye_x_off, eye_y+1.5, cz+6.2), None, False, [0.05, 0.05, 0.05]))
        SC.append((*box(cx+eye_x_off, eye_y, cz+4.5, cx+eye_x_off+0.8, eye_y+1.5, cz+6.2), None, False, [0.05, 0.05, 0.05]))
        SC.append((*box(cx-eye_x_off-0.9, eye_y+0.8, cz+5.5, cx-eye_x_off-0.7, eye_y+1.2, cz+6.0), None, False, [1, 1, 1]))
        SC.append((*box(cx+eye_x_off+0.7, eye_y+0.8, cz+5.5, cx+eye_x_off+0.9, eye_y+1.2, cz+6.0), None, False, [1, 1, 1]))

    build_shark_head(-17, 90) 
    build_shark_head( 17, 90) 

def build_estacionamiento(SC):
    PY_PARK = 0.06
    rng = np.random.default_rng(10)
    car_cols = [
        [0.85, 0.15, 0.15], [0.15, 0.35, 0.85], [0.95, 0.95, 0.95],
        [0.60, 0.60, 0.60], [0.85, 0.80, 0.15], [0.15, 0.15, 0.15],
        [0.20, 0.65, 0.30]
    ]
    
    def generar_bloque_cajones(z_start, z_end):
        for pz in range(z_start, z_end, 16):
            SC.append((*plane(-140, pz, 140, pz+0.4, y=PY_PARK), None, False, [0.7, 0.7, 0.7]))
            for cam_x in range(-130, 130, 12):
                if -25 < cam_x < 25 and z_start > 0: continue 
                if cam_x % 36 == 0:
                    SC.append((*box(cam_x-0.15, PY_PARK, pz+0.05, cam_x+0.15, 10.0, pz+0.35), None, False, [0.3, 0.3, 0.3]))
                    SC.append((*box(cam_x-0.1, 9.7, pz-1.5, cam_x+0.1, 10.0, pz+1.9), None, False, [0.3, 0.3, 0.3])) 
                    SC.append((*box(cam_x-0.15, 9.5, pz-1.6, cam_x+0.15, 9.8, pz-1.2), None, False, [1.0, 0.95, 0.6]))
                    SC.append((*box(cam_x-0.15, 9.5, pz+1.6, cam_x+0.15, 9.8, pz+2.0), None, False, [1.0, 0.95, 0.6]))
                else:
                    SC.append((*box(cam_x-0.2, PY_PARK, pz+0.0, cam_x+0.2, 3.0, pz+0.4), None, False, [0.4, 0.22, 0.08])) 
                    SC.append((*box(cam_x-1.5, 2.0, pz-1.3, cam_x+1.5, 4.5, pz+1.7), None, False, [0.15, 0.45, 0.18])) 
                    SC.append((*box(cam_x-1.1, 4.0, pz-0.9, cam_x+1.1, 6.0, pz+1.3), None, False, [0.18, 0.52, 0.22])) 
                    SC.append((*box(cam_x-0.7, 5.5, pz-0.5, cam_x+0.7, 7.2, pz+0.9), None, False, [0.22, 0.58, 0.26])) 
            
            for px in range(-140, 140, 4):
                if -25 < px < 25 and z_start > 0: continue 
                SC.append((*plane(px, pz-5, px+0.3, pz+5, y=PY_PARK), None, False, [0.8, 0.8, 0.8]))
                
                if rng.random() > 0.45:
                    c = car_cols[int(rng.integers(0, len(car_cols)))]
                    side = 1 if rng.random() > 0.5 else -1
                    cz1 = pz + 0.6 if side == 1 else pz - 4.4
                    cz2 = pz + 4.4 if side == 1 else pz - 0.6
                    
                    bY_low = PY_PARK + 0.25; bY_top = 1.2
                    SC.append((*box(px+0.6, bY_low, cz1, px+3.0, bY_top, cz2), None, False, c))
                    wCol = [0.1, 0.1, 0.1]; wR = 0.35; wW = 0.2  
                    SC.append((*box(px+0.5, PY_PARK, cz1+0.5, px+0.5+wW, PY_PARK+wR*2, cz1+1.2), None, False, wCol))
                    SC.append((*box(px+3.1-wW, PY_PARK, cz1+0.5, px+3.1, PY_PARK+wR*2, cz1+1.2), None, False, wCol))
                    SC.append((*box(px+0.5, PY_PARK, cz2-1.2, px+0.5+wW, PY_PARK+wR*2, cz2-0.5), None, False, wCol))
                    SC.append((*box(px+3.1-wW, PY_PARK, cz2-1.2, px+3.1, PY_PARK+wR*2, cz2-0.5), None, False, wCol))
                    
                    cabZ1 = cz1 + 0.8 if side == 1 else cz1 + 0.5
                    cabZ2 = cz2 - 0.5 if side == 1 else cz2 - 0.8
                    cabCol = [max(0.05, x-0.1) for x in c]
                    SC.append((*box(px+0.8, bY_top, cabZ1, px+2.8, 1.9, cabZ2), None, False, cabCol))
                    
                    gCol = [0.1, 0.15, 0.2]
                    if side == 1:
                        SC.append((*box(px+0.9, bY_top+0.1, cabZ2-0.05, px+2.7, 1.8, cabZ2+0.05), None, False, gCol))
                        SC.append((*box(px+0.9, bY_top+0.1, cabZ1-0.05, px+2.7, 1.8, cabZ1+0.05), None, False, gCol))
                        SC.append((*box(px+0.8, bY_top-0.3, cz2-0.05, px+1.2, bY_top-0.1, cz2+0.05), None, False, [1,1,1]))
                        SC.append((*box(px+2.4, bY_top-0.3, cz2-0.05, px+2.8, bY_top-0.1, cz2+0.05), None, False, [1,1,1]))
                        SC.append((*box(px+0.8, bY_top-0.2, cz1-0.05, px+2.8, bY_top-0.05, cz1+0.05), None, False, [0.8,0,0]))
                    else:
                        SC.append((*box(px+0.9, bY_top+0.1, cabZ1-0.05, px+2.7, 1.8, cabZ1+0.05), None, False, gCol))
                        SC.append((*box(px+0.9, bY_top+0.1, cabZ2-0.05, px+2.7, 1.8, cabZ2+0.05), None, False, gCol))
                        SC.append((*box(px+0.8, bY_top-0.3, cz1-0.05, px+1.2, bY_top-0.1, cz1+0.05), None, False, [1,1,1]))
                        SC.append((*box(px+2.4, bY_top-0.3, cz1-0.05, px+2.8, bY_top-0.1, cz1+0.05), None, False, [1,1,1]))
                        SC.append((*box(px+0.8, bY_top-0.2, cz2-0.05, px+2.8, bY_top-0.05, cz2+0.05), None, False, [0.8,0,0]))

    generar_bloque_cajones(-150, -90)
    generar_bloque_cajones(95, 155)

# --- NUEVA FUNCIÓN DE VALLAS PUBLICITARIAS ---
def build_vallas(SC):
    Y_BASE = 0.52
    Y_TOP = 1.52
    # Laterales Este y Oeste a lo largo del campo
    SC.append((*box(-36.0, Y_BASE, -55.0, -35.8, Y_TOP, 55.0, tx=24, ty=1), 'ad', True, None))
    SC.append((*box( 35.8, Y_BASE, -55.0,  36.0, Y_TOP, 55.0, tx=24, ty=1), 'ad', True, None))
    
    # Fondos Norte y Sur (Detrás de las porterías)
    SC.append((*box(-36.0, Y_BASE, -55.0, 36.0, Y_TOP, -54.8, tx=15, ty=1), 'ad', True, None))
    SC.append((*box(-36.0, Y_BASE,  54.8, 36.0, Y_TOP,  55.0, tx=15, ty=1), 'ad', True, None))

# --- CÁMARA ---
class Camera:
    EH=1.8; SPD=15.0; SENS=0.12; JV=7.0; GR=20.0
    def __init__(self):
        self.pos=np.array([0.0, 15.0, 80.0],dtype=np.float64)
        self.yaw=-90.0; self.pitch=-15.0
        self.vy=0.0; self.grnd=False; self._upd()
    def _upd(self):
        yr=math.radians(self.yaw); pr=math.radians(self.pitch)
        f=np.array([math.cos(yr)*math.cos(pr),math.sin(pr),math.sin(yr)*math.cos(pr)],dtype=np.float64)
        self.front=f/np.linalg.norm(f)
        up=np.array([0,1,0],dtype=np.float64)
        r=np.cross(self.front,up); self.right=r/np.linalg.norm(r)
        self.up=np.cross(self.right,self.front)
    def mouse(self,dx,dy):
        self.yaw+=dx*self.SENS
        self.pitch=max(-89.0,min(89.0,self.pitch-dy*self.SENS)); self._upd()
    def move(self,keys,dt):
        vel=self.SPD*dt
        ff=np.array([self.front[0],0,self.front[2]],dtype=np.float64)
        rr=np.array([self.right[0],0,self.right[2]],dtype=np.float64)
        if np.linalg.norm(ff)>0: ff/=np.linalg.norm(ff)
        if np.linalg.norm(rr)>0: rr/=np.linalg.norm(rr)
        old=self.pos.copy()
        if keys.get(glfw.KEY_W) or keys.get(glfw.KEY_UP):    self.pos+=ff*vel
        if keys.get(glfw.KEY_S) or keys.get(glfw.KEY_DOWN):  self.pos-=ff*vel
        if keys.get(glfw.KEY_A) or keys.get(glfw.KEY_LEFT):  self.pos-=rr*vel
        if keys.get(glfw.KEY_D) or keys.get(glfw.KEY_RIGHT): self.pos+=rr*vel
        if keys.get(glfw.KEY_SPACE) and self.grnd:
            self.vy=self.JV; self.grnd=False
        self.vy-=self.GR*dt
        self.pos[1]+=self.vy*dt
        if self.pos[1]<=self.EH: self.pos[1]=self.EH; self.vy=0.0; self.grnd=True
        px,pz=self.pos[0],self.pos[2]
        if math.sqrt(px*px+pz*pz)>250: self.pos=old; return
        
    def view(self):
        return lookat(self.pos,self.pos+self.front,self.up)

# --- APLICACIÓN PRINCIPAL ---
class App:
    W,H=1280,720
    def run(self):
        if not glfw.init(): sys.exit()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,3)
        glfw.window_hint(glfw.OPENGL_PROFILE,glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT,GL_TRUE)
        win=glfw.create_window(self.W,self.H,"Estadio 3D – Tiburones Rojos de Veracruz (HD)",None,None)
        if not win: glfw.terminate(); sys.exit()
        glfw.make_context_current(win); glfw.swap_interval(1)
        
        cam=Camera(); keys={}
        fm=[True]; lxy=[self.W/2.0,self.H/2.0]
        ui_active=[False] 
        
        def on_mouse(w,x,y):
            if ui_active[0]: return 
            if fm[0]: lxy[0]=x;lxy[1]=y;fm[0]=False
            cam.mouse(x-lxy[0],y-lxy[1]); lxy[0]=x;lxy[1]=y
            
        def on_key(w,k,sc,a,m):
            if a==glfw.PRESS:   keys[k]=True
            if a==glfw.RELEASE: keys[k]=False
            if k==glfw.KEY_ESCAPE: glfw.set_window_should_close(w,True)
            
            if k==glfw.KEY_TAB and a==glfw.PRESS:
                ui_active[0] = not ui_active[0]
                if ui_active[0]:
                    glfw.set_input_mode(w, glfw.CURSOR, glfw.CURSOR_NORMAL)
                else:
                    glfw.set_input_mode(w, glfw.CURSOR, glfw.CURSOR_DISABLED)
                    fm[0] = True 

        def on_click(w, button, action, mods):
            if ui_active[0] and button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
                cx, cy = glfw.get_cursor_pos(w)
                ww, hh = glfw.get_window_size(w)
                ndc_x = (cx / ww) * 2.0 - 1.0
                ndc_y = 1.0 - (cy / hh) * 2.0
                if -0.15 <= ndc_x <= 0.15 and -0.1 <= ndc_y <= 0.1:
                    glfw.set_window_should_close(w, True)
                    
        glfw.set_cursor_pos_callback(win,on_mouse)
        glfw.set_key_callback(win,on_key)
        glfw.set_mouse_button_callback(win,on_click)
        glfw.set_input_mode(win,glfw.CURSOR,glfw.CURSOR_DISABLED)

        prog=compileProgram(compileShader(VERT,GL_VERTEX_SHADER),compileShader(FRAG,GL_FRAGMENT_SHADER))
        spro=compileProgram(compileShader(SKYV,GL_VERTEX_SHADER),compileShader(SKYF,GL_FRAGMENT_SHADER))
        uipro=compileProgram(compileShader(UIV,GL_VERTEX_SHADER),compileShader(UIF,GL_FRAGMENT_SHADER))

        # Añadida la textura de publicidad 'ad'
        TEX={
            'grass':mk_grass(),'gout':mk_gout(),'conc':mk_conc(),
            'red':mk_red(),'sr':mk_seat(198,20,20),'sg':mk_seat(70,70,70),
            'track':mk_track(),'asp':mk_asp(), 'net':mk_net(), 'ad':mk_ad()
        }
        SC=[]
        def AT(geo,k):   SC.append((*geo,k,True,None))
        def AC(geo,col): SC.append((*geo,None,False,col))
        I=np.eye(4,dtype=np.float32)

        # SUELOS ESCALADOS
        AT(plane(-250,-250,250,250, y=0.00, tx=40,ty=40),'gout')  
        AT(plane( -160, -160, 160, 160, y=0.05, tx=24, ty=24),'asp')   
        AT(plane( -72,  -80, 72, 80, y=0.20, tx=6, ty=6),'conc')  
        AT(plane( -48,  -66, 48, 66, y=0.30, tx=4, ty=5),'track') 
        AT(plane( -38,  -56, 38, 56, y=0.50, tx=1, ty=12),'grass') 

        # LÍNEAS DE CANCHA PROFESIONALES (Blanco)
        LY = 0.52 
        AC(plane(-34,-52.5,-33.6,52.5, y=LY), [1,1,1])
        AC(plane(33.6,-52.5,34,52.5, y=LY), [1,1,1])
        AC(plane(-34,-52.5,34,-52.1, y=LY), [1,1,1])
        AC(plane(-34,52.1,34,52.5, y=LY), [1,1,1])
        AC(plane(-34,-0.2,34,0.2, y=LY), [1,1,1])
        AC(plane(-0.4,-0.4,0.4,0.4, y=LY+0.01), [1,1,1]) 
        
        r9 = 9.15
        for i in range(48):
            a0=2*math.pi*i/48; a1=2*math.pi*(i+1)/48
            x0=r9*math.cos(a0); z0=r9*math.sin(a0)
            x1b=r9*math.cos(a1); z1b=r9*math.sin(a1)
            AC(plane(min(x0,x1b)-0.2, min(z0,z1b)-0.2, max(x0,x1b)+0.2, max(z0,z1b)+0.2, y=LY),[1,1,1])

        for z_dir in [-1, 1]:
            pz = (52.5 - 16.5) * z_dir 
            AC(plane(-20.15, min(pz, pz+0.4*z_dir), 20.15, max(pz, pz+0.4*z_dir), y=LY), [1,1,1])
            AC(plane(-20.15, min(52.5*z_dir, pz), -19.75, max(52.5*z_dir, pz), y=LY), [1,1,1])
            AC(plane(19.75, min(52.5*z_dir, pz), 20.15, max(52.5*z_dir, pz), y=LY), [1,1,1])
            
            gz = (52.5 - 5.5) * z_dir 
            AC(plane(-9.16, min(gz, gz+0.4*z_dir), 9.16, max(gz, gz+0.4*z_dir), y=LY), [1,1,1])
            AC(plane(-9.16, min(52.5*z_dir, gz), -8.76, max(52.5*z_dir, gz), y=LY), [1,1,1])
            AC(plane(8.76, min(52.5*z_dir, gz), 9.16, max(52.5*z_dir, gz), y=LY), [1,1,1])

        # PORTERÍAS CON REDES PERFORADAS
        PY = 0.50
        for z_dir in [-1, 1]:
            gz = 52.5 * z_dir
            back_z = (52.5 + 2.0) * z_dir 
            
            AC(box(-3.66, PY, gz-0.1, -3.46, PY+2.44, gz+0.1), [1,1,1])
            AC(box( 3.46, PY, gz-0.1,  3.66, PY+2.44, gz+0.1), [1,1,1])
            AC(box(-3.66, PY+2.34, gz-0.1, 3.66, PY+2.54, gz+0.1), [1,1,1])
            
            zmin = min(gz, back_z)
            zmax = max(gz, back_z)
            AT(box(-3.66, PY, back_z-0.02, 3.66, PY+2.44, back_z+0.02, tx=20, ty=8), 'net')
            AT(box(-3.66, PY, zmin, -3.62, PY+2.44, zmax, tx=5, ty=8), 'net')
            AT(box( 3.62, PY, zmin,  3.66, PY+2.44, zmax, tx=5, ty=8), 'net')
            AT(box(-3.66, PY+2.40, zmin, 3.66, PY+2.42, zmax, tx=20, ty=5), 'net')

        # --- CONSTRUCCIÓN DE GRADERÍAS ---
        for row in range(20):
            h=0.3+row*0.78; rh=h+0.58
            col='sr' if row%2==0 else 'sg'
            
            # Gradas NORTE
            z_near_n=-(66+row*0.85); z_far_n=z_near_n-1.1
            AT(box(-65,h,z_far_n,65,rh,z_near_n,tx=28,ty=1),col)
            
            # Gradas SUR 
            z_near_s=66+row*0.85; z_far_s=z_near_s+1.1
            AT(box(-65, h, z_near_s, -24, rh, z_far_s, tx=12, ty=1), col) 
            AT(box(-10, h, z_near_s,  10, rh, z_far_s, tx=8, ty=1), col)  
            AT(box( 24, h, z_near_s,  65, rh, z_far_s, tx=12, ty=1), col) 
            
            # Gradas ESTE
            x_near_e=48+row*0.85; x_far_e=x_near_e+1.1
            AT(box(x_near_e,h,-70,x_far_e,rh,70,tx=1,ty=28),col)
            
            # Gradas OESTE
            x_near_w=-(48+row*0.85); x_far_w=x_near_w-1.1
            AT(box(x_far_w,h,-70,x_near_w,rh,70,tx=1,ty=28),col)

        # Muros de contención
        rh_max = 0.3 + 19*0.78 + 0.58 
        AT(box(-24, 0, 66, -23, rh_max, 83, tx=2, ty=4), 'conc')
        AT(box(-11, 0, 66, -10, rh_max, 83, tx=2, ty=4), 'conc')
        AT(plane(-23, 66, -11, 85, y=0.35, tx=3, ty=6), 'conc') 
        AT(box( 10, 0, 66,  11, rh_max, 83, tx=2, ty=4), 'conc')
        AT(box( 23, 0, 66,  24, rh_max, 83, tx=2, ty=4), 'conc')
        AT(plane( 11, 66,  23, 85, y=0.35, tx=3, ty=6), 'conc') 

        # MUROS EXTERIORES Y TORRES
        WH=18.0
        AT(box(-70,0,-86,70,WH,-83,tx=12,ty=2),'red') 
        AT(box(-70,0,83,-35,WH,86,tx=5,ty=2),'red') 
        AT(box( 35,0,83, 70,WH,86,tx=5,ty=2),'red') 
        AT(box( 67,0,-86,70,WH,86,tx=12,ty=2),'red') 
        AT(box(-70,0,-86,-67,WH,86,tx=12,ty=2),'red') 
        
        for x1,z1,x2,z2 in [(-70,-86,70,-83),(-70,83,70,86),(67,-86,70,86),(-70,-86,-67,86)]:
            AT(box(x1,WH,z1,x2,WH+2,z2,tx=10,ty=1),'conc')

        for lx,lz in [(-66,-80),(66,-80),(-66,80),(66,80)]:
            AC(cyl(lx,lz,0.8,0,32,segs=8),[0.62,0.62,0.62])
            AC(box(lx-3.5,30,lz-3.5,lx+3.5,32,lz+3.5),[1.0,1.0,0.85]) 

        build_entrada(SC)
        build_estacionamiento(SC)
        
        # --- AQUÍ INYECTAMOS LAS VALLAS PUBLICITARIAS ---
        build_vallas(SC)
        
        build_logo(SC, ox=0.0, oz=95.0, y=0.05)

        sv,sn=sky_geo()
        (box_vao, box_n), (x_vao, x_n) = ui_geo() 
        
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE); glCullFace(GL_BACK)
        proj=persp(75,self.W/self.H,0.05,800)
        lt=glfw.get_time(); t0=lt

        print("✅ Estadio Tiburones Rojos HD - Vallas Publicitarias y Túneles Activos...")
        
        while not glfw.window_should_close(win):
            now=glfw.get_time(); dt=min(now-lt,0.05); lt=now; anim=now-t0
            
            if not ui_active[0]:
                cam.move(keys,dt)
            
            glClearColor(0.52,0.78,0.96,1.0)
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
            V=cam.view()
            
            # --- DIBUJAR CIELO ---
            glDepthMask(GL_FALSE); glUseProgram(spro)
            Vs=V.copy(); Vs[0,3]=0;Vs[1,3]=0;Vs[2,3]=0
            umat(spro,'proj',proj); umat(spro,'view',Vs)
            glUniform3f(glGetUniformLocation(spro,'top'),0.10,0.30,0.70)
            glUniform3f(glGetUniformLocation(spro,'bot'),0.60,0.80,0.95)
            glUniform1f(glGetUniformLocation(spro,'tim'),float(anim)) 
            glBindVertexArray(sv); glDrawElements(GL_TRIANGLES,sn,GL_UNSIGNED_INT,None)
            glBindVertexArray(0); glDepthMask(GL_TRUE)
            
            # --- DIBUJAR ESTADIO Y ESTACIONAMIENTO ---
            glUseProgram(prog)
            umat(prog,'projection',proj); umat(prog,'view',V); umat(prog,'model',I)
            glUniform3f(glGetUniformLocation(prog,'lPos'), -20, 100, 50) 
            glUniform3f(glGetUniformLocation(prog,'lCol'), 1.0, 0.98, 0.9)
            glUniform3f(glGetUniformLocation(prog,'vPos'),*cam.pos.astype(np.float32))
            glUniform1f(glGetUniformLocation(prog,'amb'), 0.5)
            glUniform1i(glGetUniformLocation(prog,'tex'), 0)
            glActiveTexture(GL_TEXTURE0)
            
            for vao,n,tk,ut,col in SC:
                glUniform1i(glGetUniformLocation(prog,'useTex'),int(ut))
                
                if tk == 'net':
                    glUniform1i(glGetUniformLocation(prog,'isNet'), 1)
                    glDisable(GL_CULL_FACE)
                else:
                    glUniform1i(glGetUniformLocation(prog,'isNet'), 0)
                    glEnable(GL_CULL_FACE)

                if ut and tk is not None:
                    glBindTexture(GL_TEXTURE_2D,TEX[tk])
                else:
                    glUniform3f(glGetUniformLocation(prog,'sCol'),*(col if col else [0.5,0.5,0.5]))
                glBindVertexArray(vao); glDrawArrays(GL_TRIANGLES,0,n)
            glBindVertexArray(0)
            
            # --- DIBUJAR INTERFAZ DE USUARIO ---
            if ui_active[0]:
                glDisable(GL_DEPTH_TEST) 
                glUseProgram(uipro)
                
                glUniform3f(glGetUniformLocation(uipro, 'uCol'), 0.85, 0.15, 0.15)
                glBindVertexArray(box_vao); glDrawArrays(GL_TRIANGLES, 0, box_n)
                
                glUniform3f(glGetUniformLocation(uipro, 'uCol'), 1.0, 1.0, 1.0)
                glBindVertexArray(x_vao); glDrawArrays(GL_TRIANGLES, 0, x_n)
                
                glBindVertexArray(0)
                glEnable(GL_DEPTH_TEST)
                
            glfw.swap_buffers(win)
            glfw.poll_events()
            
        glfw.terminate()

if __name__ == '__main__':
    App().run()