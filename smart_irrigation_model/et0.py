"""التبخر المرجعي ET0 (مم/يوم) بمعادلة FAO-56 Penman-Monteith.

لو الإشعاع الشمسي غير معروف، يُقدر من فرق الحرارة العظمى والصغرى (FAO-56، معادلة 50).
"""
import math


def _es(t):
    return 0.6108 * math.exp(17.27 * t / (t + 237.3))


def extraterrestrial(latitude, day):
    phi = math.radians(latitude)
    dr = 1 + 0.033 * math.cos(2 * math.pi * day / 365)
    dec = 0.409 * math.sin(2 * math.pi * day / 365 - 1.39)
    ws = math.acos(-math.tan(phi) * math.tan(dec))
    return 24 * 60 / math.pi * 0.0820 * dr * (
        ws * math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.sin(ws))


def et0(tmax, tmin, humidity, wind, latitude, day, altitude=50, solar=None):
    ra = extraterrestrial(latitude, day)
    rso = (0.75 + 2e-5 * altitude) * ra
    rs = min(solar if solar is not None else 0.16 * math.sqrt(tmax - tmin) * ra, rso)
    t, es = (tmax + tmin) / 2, (_es(tmax) + _es(tmin)) / 2
    ea = humidity / 100 * es
    rnl = 4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 * (0.34 - 0.14 * math.sqrt(ea)) * (1.35 * rs / rso - 0.35)
    rn = 0.77 * rs - rnl
    delta = 4098 * _es(t) / (t + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * altitude) / 293) ** 5.26
    top = 0.408 * delta * rn + gamma * 900 / (t + 273) * wind * (es - ea)
    return max(top / (delta + gamma * (1 + 0.34 * wind)), 0.0)
