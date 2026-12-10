"""Add slide transitions and animations to the deck written by build_deck.js.

A shape name holds one or more animation specs joined by "_":
    A<nn><c|a|w>-<effect>[-anything]      e.g.  A04a-pop_A05a-pulse_bigStat
  <nn> = order on the slide, c = on click, a = after previous, w = with previous
  entrance:  fade | up (fade + rise) | zoom | wipe (from left) | wipeu (from bottom)
             flyl | flyr | flyu (fly in from left / right / bottom) | pop (zoom with bounce)
             spin (grow and turn)
  emphasis:  pulse (grow a little and back)
  motion:    float (gentle up-down bob until the slide ends; use with "w")
No slide transitions are added (any existing ones are removed).
Usage: python add_animations.py deck.pptx
"""
import re
import sys
import zipfile
import shutil
import tempfile

SPEC_RE = re.compile(r"^A(\d+)([caw])-([a-z]+)")
CNV_RE = re.compile(r'<p:cNvPr id="(\d+)" name="([^"]*)"')

# timing used to schedule "after previous" items (ms)
DUR = {"fade": 500, "up": 600, "zoom": 500, "wipe": 500, "wipeu": 800, "flyl": 650, "flyr": 650, "flyu": 650,
       "pop": 600, "spin": 700, "pulse": 500, "float": 0}
# (presetClass, presetID, presetSubtype) as PowerPoint names them
PRESET = {
    "fade": ("entr", 10, 0), "up": ("entr", 42, 0), "zoom": ("entr", 53, 16), "wipe": ("entr", 22, 8),
    "wipeu": ("entr", 22, 4), "flyl": ("entr", 2, 8), "flyr": ("entr", 2, 2), "flyu": ("entr", 2, 4),
    "pop": ("entr", 53, 16), "spin": ("entr", 31, 0), "pulse": ("emph", 6, 0), "float": ("path", 0, 0),
}


class Ids:
    def __init__(self):
        self.n = 2  # 1 = root, 2 = main sequence

    def next(self):
        self.n += 1
        return self.n


def tgt(spid):
    return f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'


def sv(v):
    return f'<p:strVal val="{v}"/>'


def behaviours(ids, spid, effect):
    d = DUR[effect]

    def anim(attr, tavs, dur=d, decel=False):
        tl = "".join(f'<p:tav tm="{tm}"><p:val>{v}</p:val></p:tav>' for tm, v in tavs)
        dc = ' decel="100000"' if decel else ""
        return (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{ids.next()}" dur="{dur}" fill="hold"{dc}/>'
                f'{tgt(spid)}<p:attrNameLst><p:attrName>{attr}</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:tavLst>{tl}</p:tavLst></p:anim>')

    def fade(dur=d):
        return (f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{ids.next()}" dur="{dur}"/>'
                f'{tgt(spid)}</p:cBhvr></p:animEffect>')

    if effect == "pulse":
        return (f'<p:animScale><p:cBhvr><p:cTn id="{ids.next()}" dur="250" autoRev="1" fill="hold"/>{tgt(spid)}</p:cBhvr>'
                f'<p:by x="112000" y="112000"/></p:animScale>')
    if effect == "float":
        return (f'<p:animMotion origin="layout" path="M 0 0 L 0 -0.025 E" pathEditMode="relative" ptsTypes="AA">'
                f'<p:cBhvr><p:cTn id="{ids.next()}" dur="2200" fill="hold"/>{tgt(spid)}'
                f'<p:attrNameLst><p:attrName>ppt_x</p:attrName><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:rCtr x="0" y="-1250"/></p:animMotion>')

    out = [f'<p:set><p:cBhvr><p:cTn id="{ids.next()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
           f'{tgt(spid)}<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
           f'<p:to>{sv("visible")}</p:to></p:set>']
    if effect in ("wipe", "wipeu"):
        flt = "wipe(left)" if effect == "wipe" else "wipe(down)"
        out.append(f'<p:animEffect transition="in" filter="{flt}"><p:cBhvr><p:cTn id="{ids.next()}" dur="{d}"/>{tgt(spid)}</p:cBhvr></p:animEffect>')
        return "".join(out)
    if effect in ("flyl", "flyr", "flyu"):
        if effect == "flyu":
            out.append(anim("ppt_x", [(0, sv("#ppt_x")), (100000, sv("#ppt_x"))]))
            out.append(anim("ppt_y", [(0, sv("1+#ppt_h/2")), (100000, sv("#ppt_y"))], decel=True))
        else:
            start = "0-#ppt_w/2" if effect == "flyl" else "1+#ppt_w/2"
            out.append(anim("ppt_x", [(0, sv(start)), (100000, sv("#ppt_x"))], decel=True))
            out.append(anim("ppt_y", [(0, sv("#ppt_y")), (100000, sv("#ppt_y"))]))
        return "".join(out)
    if effect == "zoom":
        out.append(anim("ppt_w", [(0, '<p:fltVal val="0"/>'), (100000, sv("#ppt_w"))]))
        out.append(anim("ppt_h", [(0, '<p:fltVal val="0"/>'), (100000, sv("#ppt_h"))]))
    if effect == "pop":  # overshoot to 115% then settle
        for a in ("ppt_w", "ppt_h"):
            out.append(anim(a, [(0, '<p:fltVal val="0"/>'), (65000, sv(f"#{a}*1.15")), (100000, sv(f"#{a}"))]))
        out.append(fade(250))
        return "".join(out)
    if effect == "spin":
        out.append(anim("ppt_w", [(0, '<p:fltVal val="0"/>'), (100000, sv("#ppt_w"))]))
        out.append(anim("ppt_h", [(0, '<p:fltVal val="0"/>'), (100000, sv("#ppt_h"))]))
        out.append(anim("style.rotation", [(0, '<p:fltVal val="90"/>'), (100000, '<p:fltVal val="0"/>')]))
    if effect == "up":
        out.append(anim("ppt_x", [(0, sv("#ppt_x")), (100000, sv("#ppt_x"))]))
        out.append(anim("ppt_y", [(0, sv("#ppt_y+.08")), (100000, sv("#ppt_y"))]))
    out.append(fade())
    return "".join(out)


def build_timing(items, graphic_ids, pic_ids=()):
    """items: list of (order, trigger, effect, spid) sorted by order."""
    ids = Ids()
    groups = []
    for order, trig, eff, spid in items:
        if trig == "c" or not groups:
            groups.append({"auto": trig != "c", "pars": []})
            groups[-1]["pars"].append([(trig, eff, spid)])
        elif trig == "w":
            groups[-1]["pars"][-1].append((trig, eff, spid))
        else:  # after previous
            groups[-1]["pars"].append([(trig, eff, spid)])

    grp_count = {}   # spid -> next grpId
    bld = []         # (spid, grpId)
    group_xml = []
    for g in groups:
        outer_id = ids.next()
        if g["auto"]:
            cond = '<p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond>'
        else:
            cond = '<p:cond delay="indefinite"/>'
        t = 0
        pars_xml = []
        for pi, par in enumerate(g["pars"]):
            inner_id = ids.next()
            effects = []
            for ei, (trig, eff, spid) in enumerate(par):
                if pi == 0 and ei == 0:
                    node = "clickEffect" if trig == "c" else ("withEffect" if trig == "w" else "afterEffect")
                else:
                    node = "withEffect" if ei > 0 else "afterEffect"
                cls, pid, sub = PRESET[eff]
                gid = grp_count.get(spid, 0)
                grp_count[spid] = gid + 1
                bld.append((spid, gid))
                extra = ' repeatCount="indefinite" autoRev="1" accel="50000" decel="50000"' if eff == "float" else ""
                eid = ids.next()
                effects.append(
                    f'<p:par><p:cTn id="{eid}" presetID="{pid}" presetClass="{cls}" presetSubtype="{sub}"{extra} fill="hold" grpId="{gid}" nodeType="{node}">'
                    f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{behaviours(ids, spid, eff)}</p:childTnLst></p:cTn></p:par>')
            pars_xml.append(f'<p:par><p:cTn id="{inner_id}" fill="hold"><p:stCondLst><p:cond delay="{t}"/></p:stCondLst>'
                            f'<p:childTnLst>{"".join(effects)}</p:childTnLst></p:cTn></p:par>')
            t += max(DUR[e] for _, e, _ in par)
        group_xml.append(f'<p:par><p:cTn id="{outer_id}" fill="hold"><p:stCondLst>{cond}</p:stCondLst>'
                         f'<p:childTnLst>{"".join(pars_xml)}</p:childTnLst></p:cTn></p:par>')

    bld_xml = []
    for spid, gid in bld:
        if spid in pic_ids:
            continue  # pictures need no build entry
        if spid in graphic_ids:
            bld_xml.append(f'<p:bldGraphic spid="{spid}" grpId="{gid}"><p:bldAsOne/></p:bldGraphic>')
        else:
            bld_xml.append(f'<p:bldP spid="{spid}" grpId="{gid}" animBg="1"/>')

    return ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            + "".join(group_xml) +
            '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            '</p:childTnLst></p:cTn></p:par></p:tnLst>'
            f'<p:bldLst>{"".join(bld_xml)}</p:bldLst></p:timing>')


def process_slide(xml, idx):
    pic_ids = set(re.findall(r'<p:pic>\s*<p:nvPicPr>\s*<p:cNvPr id="(\d+)"', xml))
    graphic_ids = set(re.findall(r'<p:graphicFrame>\s*<p:nvGraphicFramePr>\s*<p:cNvPr id="(\d+)"', xml))
    items = []
    seen = set()
    for m in CNV_RE.finditer(xml):
        spid, name = m.groups()
        if spid in seen:
            continue
        seen.add(spid)
        for part in name.split("_"):
            s = SPEC_RE.match(part)
            if s and s.group(3) in PRESET:
                items.append((int(s.group(1)), s.group(2), s.group(3), spid))
    items.sort(key=lambda x: x[0])

    xml = re.sub(r"<mc:AlternateContent[^>]*>\s*<mc:Choice[^>]*>\s*<p:transition.*?</mc:AlternateContent>"
                 r"|<p:transition.*?</p:transition>|<p:timing>.*?</p:timing>", "", xml, flags=re.S)
    extra = build_timing(items, graphic_ids, pic_ids) if items else ""
    if "</p:clrMapOvr>" in xml:
        xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + extra, 1)
    else:
        xml = xml.replace("</p:cSld>", "</p:cSld>" + extra, 1)
    return xml, len(items)


def main(path):
    tmp = tempfile.mktemp(suffix=".pptx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename.endswith("/"):
                continue  # folder entries upset some cloud viewers
            data = zin.read(info.filename)
            m = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", info.filename)
            if m:
                xml, n = process_slide(data.decode("utf-8"), int(m.group(1)))
                print(f"slide {m.group(1)}: {n} animation steps")
                data = xml.encode("utf-8")
            zout.writestr(info, data)
    shutil.move(tmp, path)


if __name__ == "__main__":
    main(sys.argv[1])
