
import numpy as np

# CIEDE2000 implementation (vectorized light version)
def _ciede2000(Lab1, Lab2):
    L1,a1,b1 = Lab1[...,0], Lab1[...,1], Lab1[...,2]
    L2,a2,b2 = Lab2[...,0], Lab2[...,1], Lab2[...,2]
    avgLp = 0.5*(L1+L2)
    C1 = np.sqrt(a1*a1 + b1*b1); C2 = np.sqrt(a2*a2 + b2*b2)
    avgC = 0.5*(C1+C2)
    G = 0.5*(1 - np.sqrt((avgC**7)/((avgC**7)+(25**7))))
    a1p = (1+G)*a1; a2p = (1+G)*a2
    C1p = np.sqrt(a1p*a1p + b1*b1); C2p = np.sqrt(a2p*a2p + b2*b2)
    avgCp = 0.5*(C1p+C2p)
    h1p = np.degrees(np.arctan2(b1,a1p)) % 360
    h2p = np.degrees(np.arctan2(b2,a2p)) % 360
    dhp = h2p - h1p
    dhp = dhp - 360*(dhp>180) + 360*(dhp<-180)
    dLp = L2-L1
    dCp = C2p-C1p
    dHp = 2*np.sqrt(C1p*C2p)*np.sin(np.radians(dhp/2.0))
    avgHp = h1p + dhp/2.0
    avgHp += 360*(np.abs(h1p-h2p)>180) * ((avgHp<180)*180 - (avgHp>=180)*180)
    T = 1 - 0.17*np.cos(np.radians(avgHp-30)) + 0.24*np.cos(np.radians(2*avgHp)) + 0.32*np.cos(np.radians(3*avgHp+6)) - 0.20*np.cos(np.radians(4*avgHp-63))
    Sl = 1 + (0.015*(avgLp-50)**2)/np.sqrt(20+(avgLp-50)**2)
    Sc = 1 + 0.045*avgCp
    Sh = 1 + 0.015*avgCp*T
    delthetarad = np.radians(30*np.exp(-((avgHp-275)/25)**2))
    Rc = 2*np.sqrt((avgCp**7)/((avgCp**7)+(25**7)))
    Rt = -Rc*np.sin(2*delthetarad)
    Kl=1; Kc=1; Kh=1
    dE = np.sqrt((dLp/(Kl*Sl))**2 + (dCp/(Kc*Sc))**2 + (dHp/(Kh*Sh))**2 + Rt*(dCp/(Kc*Sc))*(dHp/(Kh*Sh)))
    return dE

def rgb2lab(rgb):
    # assume sRGB 0..255
    rgb = rgb/255.0
    def f(t):
        return np.where(t>0.04045, ((t+0.055)/1.055)**2.4, t/12.92)
    r,g,b = f(rgb[...,0]), f(rgb[...,1]), f(rgb[...,2])
    X = r*0.4124 + g*0.3576 + b*0.1805
    Y = r*0.2126 + g*0.7152 + b*0.0722
    Z = r*0.0193 + g*0.1192 + b*0.9505
    Xn,Yn,Zn = 0.95047,1.0,1.08883
    x,y,z = X/Xn, Y/Yn, Z/Zn
    def f2(t):
        return np.where(t>0.008856, np.cbrt(t), 7.787*t+16/116)
    fx,fy,fz = f2(x),f2(y),f2(z)
    L = 116*fy-16; a = 500*(fx-fy); b = 200*(fy-fz)
    return np.stack([L,a,b],axis=-1)

def deltaE00_patch(patch_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
    Lab1 = rgb2lab(patch_rgb.reshape(-1,1,3))
    Lab2 = rgb2lab(ref_rgb.reshape(1,1,3)).repeat(Lab1.shape[0], axis=0)
    dE = _ciede2000(Lab1, Lab2)
    return float(np.median(dE))
