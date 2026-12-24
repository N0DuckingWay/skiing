"""Tests of resort_page.py: the functions of the 3D page, and what the page does in a stand-in for a browser.

The scripts run in the JavaScript engine of macOS; where it is missing those tests are skipped. It has no page, so
BROWSER stands in for one, with a plotly that only keeps what it is given.

    python -m pytest difficulty_model/tests/test_resort_page.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import plotly.graph_objects as go
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_dashboard as md  # noqa: E402
import resort_page as rp  # noqa: E402

JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"     # the JavaScript engine of macOS
needs_jsc = pytest.mark.skipif(not Path(JSC).exists(), reason="needs the JavaScript engine of macOS")


def run_js(tmp_path, code, before=None):
    """What the last line of a script prints, as Python values. LOGIC_JS comes before the script, or `before`."""
    file = tmp_path / "t.js"
    file.write_text((rp.LOGIC_JS if before is None else before) + "\n" + code)
    done = subprocess.run([JSC, str(file)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    return json.loads(done.stdout.splitlines()[-1])


# ---------------------------------------------------------------- colours, counts and filters

RUNS_JS = """const R=[["w1","dev_unseen","dev",1,[2],[[100,310,590,0]]],["w2","dev_unseen","dev",1,[1],[[50,900,50,0]]],
 ["w3","dev_unseen","dev",3,[1],[[0,600,300,100]]],["w4","dev_unseen","dev",2,[1],[[0,520,450,30]]],
 ["w5","unrated","",null,[2],[[0,0,1000,0]]],["w6","held_back","",null,null,null],["w7","dropped","",1,null,null],
 ["w8","test_out","test",0,[1],[[200,800,0,0]]]]
 .map(([k,kind,evidence,y,c,p])=>({k,kind,evidence,y,c,p}));"""


@needs_jsc
def test_colour_groups(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """
        print(JSON.stringify(["diff","official","model"].map(mode=>R.map(r=>groupOf(r,mode,0)))))""")
    assert got == [["harder1", "same", "easier2", "easier1", "none", "none", "none", "harder1"],
                   ["c1", "c1", "c3", "c2", "none", "none", "none", "c0"],   # w7 is left out: no colour, though it has a rating
                   ["c2", "c1", "c1", "c1", "c2", "none", "none", "c1"]]


@needs_jsc
def test_the_legend_counts_development_and_test_runs_apart(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """
        print(JSON.stringify([legendCounts(R,"diff",0),legendCounts(R,"model",0).c2,
          [{dev:12,test:3,other:2},{dev:1200,test:0,other:0},{dev:0,test:0,other:0}].map(countWords)]))""")
    assert got[0]["harder1"] == {"dev": 1, "test": 1, "other": 0} and got[0]["none"] == {"dev": 0, "test": 0, "other": 3}
    assert got[1] == {"dev": 1, "test": 0, "other": 1}
    assert list(got[0]) == ["easier2", "easier1", "same", "harder1", "harder2", "none"]     # one order, whatever the runs are
    assert got[2] == ["12 development, 3 test, 2 without a comparison", "1,200 development", "no runs"]


@needs_jsc
def test_filters(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """const kept=(only,cls)=>R.filter(r=>isKept(r,only,cls,0)).map(r=>r.k);
        print(JSON.stringify([kept(0,null).length,kept(1,null),kept(0,1),kept(1,1)]))""")
    assert got == [8, ["w1", "w3", "w4", "w8"], ["w1", "w2"], ["w1"]]       # w7 was left out, so it is no intermediate run here


# ---------------------------------------------------------------- the ground and what lies on it

@needs_jsc
def test_a_loaded_file_is_in_metres(tmp_path):
    got = run_js(tmp_path, """
        const F={x0:500000,y0:4800000,base:2000,terrain:{step:10,z:[0,1,2,3].map(j=>[0,1,2,3].map(i=>1000+30*i-20*j))},
         runs:[{k:"w1",kind:"test_in",l:[[120,170,1002,300,0,1090]]}],areas:[{k:"w8",l:[[0,0,1000,300,0,1090]]}],
         lifts:[{k:"w9",l:[0,0,1000,300,300,1030]}]};
        F.terrain.z[3][3]=null; const M=toMetres(F,{test_in:{evidence:"test"}});
        print(JSON.stringify([M.step,M.z[0][1],M.z[3][3],M.runs[0].l,M.areas[0].l,M.lifts[0].l,surfaceAt(M,12,17),
          shade(M.z,M.step)[1][1],M.runs[0].evidence,["diff","official","model"].map(mode=>groupOf(M.areas[0],mode,0)),
          runLabels(M.areas,[],[])[0].label]))""")
    assert got[:3] == [10, 2103, None]
    assert got[3] == [[12, 17, pytest.approx(2100.2), 30, 0, 2109]] and got[4] == [[0, 0, 2100, 30, 0, 2109]]
    assert got[5] == [0, 0, 2100, 30, 30, 2103]
    assert got[6] == pytest.approx(2100.2) and got[7] == pytest.approx(0.9004, abs=1e-4)    # the vertex lies on the drawn ground
    assert got[8:] == ["test", ["none"] * 3, "Unnamed, mapped as an area [w8]"]               # an area needs no other care


@needs_jsc
def test_shade_and_ground_height(tmp_path):
    got = run_js(tmp_path, """const plane=(a,b)=>[0,1,2,3].map(j=>[0,1,2,3].map(i=>100+a*10*i+b*10*j));
        const flat=shade(plane(.3,-.2),10).flat();
        print(JSON.stringify([Math.max(...flat)-Math.min(...flat),shade(plane(.3,-.3),10)[1][1],shade(plane(-.3,.3),10)[1][1],
          surfaceAt({step:10,z:plane(.3,-.2)},12,17),surfaceAt({step:10,z:[[1,null],[1,1]]},5,5),
          shade([[1,null],[1,1]],10)[0][1]]))""")
    assert got[0] < 1e-9                                         # a plane has one shade, edges included
    assert got[1] > 0.9 > 0.4 > got[2]                           # facing the light, and away from it
    assert got[3] == pytest.approx(100.2) and got[4] is None and got[5] is None


@needs_jsc
def test_the_ground_height_is_never_below_the_drawn_ground(tmp_path):
    """Plotly draws a cell of a large grid as two triangles that meet in the line from south-east to north-west."""
    got = run_js(tmp_path, """const valley={step:10,z:[[0,8],[8,0]]}, ridge={step:10,z:[[8,0],[0,8]]};
        print(JSON.stringify([surfaceAt(valley,5,5),surfaceAt(ridge,5,5),surfaceAt(ridge,2.5,2.5),surfaceAt(ridge,10,10),
          [[-1,5],[5,-1],[11,5],[5,11]].map(([x,y])=>surfaceAt(ridge,x,y))]))""")
    assert got == [8, 4, pytest.approx(5), 8, [None] * 4]        # on that line; between the nodes; at the last node; outside


@needs_jsc
def test_the_ground_reaches_its_last_row_whatever_the_step(tmp_path):
    """Steps are seldom whole numbers: here the last row, divided by the step, lies a rounding error outside of the last cell."""
    got = run_js(tmp_path, """const M={step:24.760010770584927,z:Array.from({length:95},(_,j)=>[j,j,j])};
        const [east,north]=groundSize(M);
        print(JSON.stringify([north/M.step-93,surfaceAt(M,30,north),surfaceAt(M,east,north),surfaceAt(M,30,north+.01),
          surfaceAt(M,east+.01,30)]))""")
    assert got[0] > 1                                            # otherwise this test shows nothing
    assert got[1:] == [pytest.approx(94), pytest.approx(94), None, None]        # a centimetre further there is no ground


@needs_jsc
def test_marks_stand_on_the_highest_ground_or_at_the_nearest_known_height(tmp_path):
    """A mark is the scale bar, from one x to another, or the N, at one place."""
    got = run_js(tmp_path, """const n=null, M={step:10,z:[[n,n,n,n,n],[n,1,7,3,n],[2,2,2,2,n],[2,2,9,2,n]]};
        const at=(...place)=>markHeight(M,...place);
        print(JSON.stringify([at(10,30,15),at(12,14,15),at(20,20,30),at(25,40,25),at(10,30,5),at(0,5,5),at(40,40,30),
          at(0,40,0)]))""")
    assert got[:3] == [pytest.approx(4.5), pytest.approx(3.9), 9]       # the top between two ends; a short stretch; one place
    assert got[3] == pytest.approx(5.5)                          # partly over a gap: only the ground that is there counts
    assert got[4:] == [7, 1, 2, 7]                               # no ground: the nearest node, of equally near ones the highest


@needs_jsc
def test_lines_lie_on_the_ground(tmp_path):
    """A line has a vertex at least every 25 m, 4 m above the ground or its own height, whichever is higher."""
    got = run_js(tmp_path, """const M={step:100,z:[[0,0,0],[0,40,0],[0,0,0]]};
        const line=drape(M,[[0,0,0,200,0,100],[100,0,0,100,200,0]]);
        print(JSON.stringify([line,joined([line,line]).x.length,raised(line,2).z.slice(0,2),raised(line,2).z[9]]))""")
    line = got[0]
    assert line["x"][:9] == [25 * i for i in range(9)] and line["x"][9] is None and line["x"][-1] is None
    assert line["z"][:9] == [4 + 12.5 * i for i in range(9)]                    # its own height, above the flat ground
    assert line["y"][10:19] == [25 * i for i in range(9)]
    assert line["z"][10:19] == [4, 14, 24, 34, 44, 34, 24, 14, 4]               # over the hill that its two ends know nothing of
    assert got[1] == 2 * len(line["x"]) and got[2] == [6, 18.5] and got[3] is None


@needs_jsc
def test_the_axes_hold_the_ground_and_every_line(tmp_path):
    """A line may lie beside a gap in the ground or, if it is an area, outside of it; plotly would cut it off."""
    got = run_js(tmp_path, """const M={step:10,z:[[100,null,null],[110,null,null]],runs:[{l:[[0,0,100,20,10,190]]}],
          areas:[{l:[[0,0,60,-7,18,110]]}],lifts:[{l:[0,0,100,20,0,170]}]};
        print(JSON.stringify([axisRanges(M),axisRanges({...M,runs:[],areas:[],lifts:[]})]))""")
    assert got == [{"x": [-7, 20], "y": [0, 18], "z": [55, 205]}, {"x": [0, 20], "y": [0, 10], "z": [95, 125]}]


@needs_jsc
def test_scale_bar_is_about_a_quarter_of_the_width(tmp_path):
    got = run_js(tmp_path, "print(JSON.stringify([600,1500,3900,9000,30000].map(barLength)))")
    assert got == [200, 500, 1000, 2000, 2000]


# ---------------------------------------------------------------- the view

@needs_jsc
def test_one_metre_is_as_long_on_every_axis(tmp_path):
    got = run_js(tmp_path, """const G={x:[0,4000],y:[0,2000],z:[1500,2500]},P={x:4000,y:1000,z:1500};
        print(JSON.stringify([aspect(G,1),aspect(G,2),centreOn(P,G,1),centreOn(P,G,2),[1,1.5,2].map(exaggerationNote),
          pointAt(centreOn({x:700,y:1900,z:2100},G,1.5),G,1.5)]))""")
    assert got[0] == {"x": 2, "y": 1, "z": 0.5} and got[1] == {"x": 2, "y": 1, "z": 1}      # 4,000, 2,000 and 1,000 m; then only
    assert got[2] == {"x": 1, "y": 0, "z": -0.25} and got[3] == {"x": 1, "y": 0, "z": -0.5}         # the height doubles
    assert got[4] == ["Heights 1x: true to scale", "Heights 1.5x: slopes look steeper than they are",
                      "Heights 2x: slopes look steeper than they are"]
    assert got[5] == pytest.approx({"x": 700, "y": 1900, "z": 2100})            # pointAt takes the centre back to metres


@needs_jsc
def test_the_camera_turns_to_a_run(tmp_path):
    got = run_js(tmp_path, """const G={x:[0,4000],y:[0,4000],z:[0,1000]},V={eye:{x:0,y:-3,z:4},center:{x:0,y:0,z:0}};
        const run={x:[1000,1000,null],y:[1000,3000,null],z:[0,400,null]}, tiny={x:[0,10],y:[0,0],z:[0,0]};
        print(JSON.stringify([moved(V,{x:1,y:1,z:0}),closeUp(V,run,G,1),closeUp(V,tiny,G,1)]))""")
    assert got[0]["eye"] == {"x": 1, "y": -2, "z": 4} and got[0]["center"] == {"x": 1, "y": 1, "z": 0}      # nothing but a shift
    close = got[1]
    assert close["center"] == {"x": -0.5, "y": 0, "z": pytest.approx(-0.15)}    # the middle of the run
    offset = [close["eye"][axis] - close["center"][axis] for axis in "xyz"]
    assert offset == pytest.approx([0, -0.6 * 1.6, 0.8 * 1.6])      # seen from the same side, 1.6 times its length away
    near = [got[2]["eye"][axis] - got[2]["center"][axis] for axis in "xyz"]
    assert sum(part ** 2 for part in near) ** 0.5 == pytest.approx(0.25)        # a tiny run still has some ground around it


PICK_JS = """
const flat={step:1,z:[[0,0,0],[0,0,0],[0,0,0]]}, box={left:0,top:0,width:200,height:200}, eye={x:1,y:1,z:50};
const matrix=screenMatrix({projection:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],view:[1,0,0,0,0,1,0,0,0,0,1,0,-1,-1,0,1],
                           model:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]},[1,1,1]);      // x 0-2 is left to right, y 0-2 bottom to top
const at=(...line)=>({x:line.map(p=>p&&p[0]),y:line.map(p=>p&&p[1]),z:line.map(p=>p&&p[2])});
const lines=[["low",at([0,.2,0],[2,.2,0])],["high",at([0,1.8,0],[.5,1.8,0],null,[1.5,1.8,0],[2,1.8,0])],
             ["near",at([0,.3,0],[2,.3,0])]];
"""


@needs_jsc
def test_picking_finds_the_nearest_line(tmp_path):
    """Also between two vertices, but not across the gap between two parts, and not from further than 12 pixels."""
    got = run_js(tmp_path, PICK_JS + """
        const pick2=(x,y,sets=[lines])=>nearestLine(sets,flat,matrix,box,eye,x,y);
        print(JSON.stringify([pick2(90,181),pick2(90,174),pick2(20,20),pick2(100,20),pick2(100,100),pick2(20,9),pick2(20,7),
          pick2(90,174,[[lines[0]],[lines[2]]])]))""")
    assert got == ["low", "near", "high", None, None, "high", None, "low"]      # the last: the first set has a line within reach


@needs_jsc
def test_picking_leaves_out_what_lies_behind_a_hill(tmp_path):
    got = run_js(tmp_path, PICK_JS + """
        const hill={step:1,z:[0,0,30,0,0,0].map(h=>[h,h,h])}, run=[["behind",at([0,4,0],[2,4,0])]], wide=[...matrix];
        wide[5]=.4; const from=(y,z)=>nearestLine([run],hill,wide,box,{x:1,y,z},100,40);
        print(JSON.stringify([from(-20,40),from(-20,400),from(20,40)]))""")
    assert got == [None, "behind", "behind"]            # low from the south, high from the south, and from the other side


# ---------------------------------------------------------------- the two boxes

@needs_jsc
def test_finding_a_resort(tmp_path):
    got = run_js(tmp_path, """
        const E=["Heavenly Hill, NY","Heavenly Mountain Resort, CA","Mont Orford, QC","Domaine à Liguori, QC","Big Bear, CA"]
          .map((label,i)=>({key:"w"+(i+1),label})), key=e=>e&&e.key;
        print(JSON.stringify([key(pick("heavenly",E)),matches("heavenly",E).map(key),key(pick("heavenly mountain",E)),
          key(pick("orford MONT",E)),key(pick("domaine a",E)),key(pick("nowhere",E)),matches("",E).length,
          matches("ca",E).map(key)]))""")
    assert got == [None, ["w1", "w2"], "w2", "w3", "w4", None, 5, ["w2", "w5"]]     # two match "heavenly": the list stays open


@needs_jsc
def test_the_best_matches_come_first(tmp_path):
    got = run_js(tmp_path, """const E=["Baltazar, NY","Mount Alta, ID","Alta Ski Area, UT","Saint-Côme, QC","Snow's Hill, VT"]
          .map((label,i)=>({key:"w"+(i+1),label})), keys=text=>matches(text,E).map(e=>e.key);
        print(JSON.stringify([keys("alta"),keys("ALTA, ut"),keys("saint come"),keys("snows"),keys("bal zar"),pick("  ",E)]))""")
    assert got == [["w3", "w2", "w1"], ["w3"], ["w4"], ["w5"], ["w1"], None]    # starts with it, has the word, has the letters


@needs_jsc
def test_order_of_the_resorts_and_the_one_that_opens(tmp_path):
    got = run_js(tmp_path, """const E=[["a",false,90],["b",true,0],["c",true,5],["d",false,0],["e",true,70],["f",true,70]]
          .map(([key,named,dev])=>({key,named,dev}));
        print(JSON.stringify([resortOrder(E).map(e=>e.key),openingResort(E).key,openingResort(E.slice(0,1)).key]))""")
    assert got == [["c", "e", "f", "b", "a", "d"], "e", "a"]                    # a page with nameless resorts only opens one too


@needs_jsc
def test_finding_a_run(tmp_path):
    got = run_js(tmp_path, """
        const F=[{column:"length_m"},{column:"ele_max"}],C=["easy","intermediate","advanced","expert"];
        const R=[["w1","Lower Mine",1,"dev_unseen",[900,2300]],["w22","Lower Mine",2,"dev_unseen",[640,2310]],
                 ["w2",null,null,"held_back",[640,2310]],["w5","Easy Rider",0,"test_out",[1200,2000]],
                 ["r4","Bowl",null,"area",null]]
          .map(([k,n,y,kind,f])=>({k,n,y,kind,f}));
        const L=runLabels(R,F,C),key=e=>e&&e.key;
        print(JSON.stringify([L.map(e=>e.label),key(pick("w2",L)),key(pick("22",L)),key(pick("lower mine",L)),
          key(pick("rider",L)),key(pick("unnamed",L)),inOrder(L).map(key)]))""")
    assert got == [["Lower Mine, 900 m, top 2,300 m, intermediate [w1]", "Lower Mine, 640 m, top 2,310 m, advanced [w22]",
                    "Unnamed, 640 m, top 2,310 m, rating held back [w2]", "Easy Rider, easy [w5]",
                    "Bowl, mapped as an area [r4]"],
                   "w2", "w22", None, "w5", "w2", ["r4", "w5", "w22", "w1", "w2"]]          # by name, those without one last


@needs_jsc
def test_a_run_id_works_for_a_run_of_any_resort(tmp_path):
    """And it means that run, even where the same figures stand inside the id of a run of this resort."""
    got = run_js(tmp_path, """const L=[{key:"w51234",label:"Mine [w51234]"}], K=new Map([["w51234",0],["w1234",0],["r77",0]]);
        print(JSON.stringify(["w1234","1234","R77"," 77 ","mine","w999",""].map(text=>runMeant(text,L,K))))""")
    assert got == ["w1234", "w1234", "r77", "r77", "w51234", None, None]


@needs_jsc
def test_what_moving_over_a_run_shows(tmp_path):
    got = run_js(tmp_path, """const C=["easy","intermediate","advanced","expert"], T="Candidate 2 (F5)";
        const run=(n,kind,y,c)=>aboutRun({n,kind,y,c},C,1,T);
        print(JSON.stringify([run("Mine","dev_unseen",1,[0,2,0]),run(null,"held_back",null,null),run("X","unrated",null,[0,3,0]),
          run("Y","dropped",2,null),run("Z","area",null,null)]))""")
    assert got == [["Mine", "Official rating: intermediate", "Candidate 2 (F5): advanced"],
                   ["Unnamed", "Official rating: held back"],
                   ["X", "Official rating: none", "Candidate 2 (F5): expert"], ["Y", "Left out of the modeling"],
                   ["Z", "Mapped as an area: no prediction"]]


# ---------------------------------------------------------------- the address

@needs_jsc
def test_address(tmp_path):
    got = run_js(tmp_path, """const s={resort:"w1",run:"w9",model:3,mode:"diff",only:1,cls:2,x:1.5};
        print(JSON.stringify([readHash(writeHash(s)),readHash("#run=w9").run,readHash("#mode=nonsense").mode,readHash("#x=7").x,
          readHash("#run=w9").model,readHash("#model=9").model]))""")
    assert got == [{"resort": "w1", "run": "w9", "model": 3, "mode": "diff", "only": 1, "cls": 2, "x": 1.5}, "w9", "diff", 1,
                   None, None]


@needs_jsc
def test_the_address_leaves_out_what_is_not_set(tmp_path):
    got = run_js(tmp_path, """
        print(JSON.stringify([readHash(""),writeHash(readHash("")),writeHash({...readHash(""),run:"w9",model:2,cls:0}),
          readHash("#cls=0&only=0").cls,readHash("#run=%E0%A4%A&resort=a%20b"),readHash("#run=").run]))""")
    empty = {"resort": None, "run": None, "model": None, "mode": "diff", "only": 0, "cls": None, "x": 1}
    assert got == [empty, "#", "#run=w9&model=2&cls=0", 0, {**empty, "run": "%E0%A4%A", "resort": "a b"}, None]


# ---------------------------------------------------------------- the page

@needs_jsc
def test_scripts_have_no_syntax_errors(tmp_path):
    # Together, as on the page: a name that is used twice is an error.
    (tmp_path / "s.js").write_text("\n".join([md.THEME_JS, rp.LOGIC_JS, rp.PAGE_JS]))
    done = subprocess.run([JSC, "-e", f'checkSyntax("{tmp_path / "s.js"}")'], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


COLORS = {"classes": md.GROUND_CLASS_COLORS, "differences": md.DIFFERENCE_COLORS, "bands": md.BAND_COLORS,
          "signs": md.CLASS_SIGNS}
FREEZE = "Models frozen 2026-12-23, 1a2b3c4d. The test sets have not been opened yet."
CONTROLS = ("resort", "resort-list", "run", "run-list", "mode", "model", "only", "official-class", "exaggeration",
            "exaggeration-note", "reset", "plot", "legend", "message")


def html_of(folder="resorts", quick=False):
    return rp.page_html("/* plotly.js v0 */", md.PAGE_CSS, md.THEME_JS, md.top_bar("resorts"), FREEZE, COLORS, folder, quick)


def test_the_page_has_every_control_and_loads_nothing_from_the_network():
    html = html_of(quick=True)
    for name in CONTROLS:
        assert f'id="{name}"' in html
    assert "<datalist" not in html and html.count('role="combobox"') == html.count('role="listbox"') == 2
    assert re.findall(r'<script[^>]+src="([^"]+)"', html) == ["resorts/index.js"] and FREEZE in html
    assert md.THEME_JS in html[:html.index("</head>")]
    assert "smoke test, not results" in html and "smoke test, not results" not in html_of()
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert not re.search(r'<(img|link|iframe)\b[^>]*(src|href)="(https?:)?//', html)
    assert re.search(r'<option value="1" selected>', html[html.index('id="exaggeration"'):])
    assert all(color in html for color in (*md.GROUND_CLASS_COLORS, *md.DIFFERENCE_COLORS.values(),
                                           *md.BAND_COLORS["light"], *md.BAND_COLORS["dark"]))


def test_the_parts_of_the_page_fit_together():
    html = html_of("resorts_part")
    assert re.findall(r'<script[^>]+src="([^"]+)"', html) == ["resorts_part/index.js"]
    names = re.findall(r'\bid="([^"]+)"', html)
    assert len(names) == len(set(names))
    for name in re.findall(r'\b(?:for|aria-controls|aria-labelledby|aria-describedby)="([^"]+)"', html):
        assert name in names, name
    assert set(re.findall(r'byId\("([^"]+)"\)', rp.PAGE_JS)) <= set(names)      # the script asks for nothing the page lacks
    assert html.count(md.top_bar("resorts")) == 1 and "<main>" in html and not re.search(r"{{|{%", html)
    assert max(len(line) for line in (rp.LOGIC_JS + rp.PAGE_JS).splitlines()) <= 130


BROWSER = """
globalThis.window = globalThis;
class Tag {
  constructor(name) { Object.assign(this, { name, children: [], heard: {}, style: {}, dataset: {}, attributes: {}, hidden: false,
    value: "", checked: false, textContent: "", className: "" }); }
  append(...tags) { this.children.push(...tags); for (const tag of tags) if (tag.name === "script") load(tag); }
  replaceChildren(...tags) { this.children = []; this.append(...tags); }
  remove() {}
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener(name, act) { (this.heard[name] = this.heard[name] || []).push(act); }
  fire(name, event = {}) {
    for (const act of this.heard[name] || []) act({ preventDefault() {}, target: this, buttons: 0, button: 0, ...event }); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; }
  querySelector() { return this; }
  contains() { return true; }
  scrollIntoView() {}
  select() { this.selected = true; }
  blur() { this.fire("blur"); }
  get text() { return this.textContent + this.children.map(tag => tag.text).join(" "); }
}
const TAGS = Object.fromEntries(IDS.map(id => [id, new Tag(id)])), page = new Tag("window"), root = new Tag("html");
for (const id of HIDDEN) TAGS[id].hidden = true;
const SAVED = [], DRAWN = [], LOADED = [];
globalThis.document = { documentElement: root, head: new Tag("head"), getElementById: id => TAGS[id] || null,
  createElement: name => new Tag(name), addEventListener() {}, dispatchEvent() {} };
globalThis.addEventListener = (name, act) => page.addEventListener(name, act);
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.requestAnimationFrame = act => act();
globalThis.location = { hash: HASH };
const save = how => (state, title, address) => { location.hash = address; SAVED.push([how, address]); };
globalThis.history = { pushState: save("push"), replaceState: save("replace") };
function load(tag) {                    // what a browser does with a new script tag: later, and well or badly
  LOADED.push(tag.src);
  const key = tag.src.split("/")[1].split(".")[0], file = FILES[key];
  Promise.resolve().then(() => { if (!file) return tag.onerror();
    (window.RESORTS = window.RESORTS || {})[key] = JSON.parse(JSON.stringify(file)); tag.onload(); });
}
const ONE = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
globalThis.Plotly = { react(box, data, layout, config) {
  DRAWN.push({ data, layout: JSON.parse(JSON.stringify(layout)), config });
  box.data = data; box.layout = layout;
  const ranges = ["x", "y", "z"].map(axis => layout.scene[axis + "axis"].range), size = ranges.map(([low, high]) => high - low);
  const flat = [2/size[0],0,0,0, 0,2/size[1],0,0, 0,0,0,0, -1,-1,0,1];      // from straight above, the ground fills the picture
  box._fullLayout = { scene: { _scene: { getCamera: () => box.layout.scene.camera, dataScale: [1, 1, 1],
    glplot: { cameraParams: { projection: ONE, view: ONE, model: flat } } } } };
  return Promise.resolve(box); } };
"""         # what the scripts of the page use of a browser and of plotly; needs IDS, HASH, FILES and INDEX before it
STORY = """
const shown = () => { const last = DRAWN[DRAWN.length - 1]; return last && { names: last.data.map(trace => trace.name),
  camera: last.layout.scene.camera, revision: last.layout.uirevision, aspect: last.layout.scene.aspectratio }; };
const now = () => ({ hash: location.hash, message: TAGS.message.textContent, resort: TAGS.resort.value, run: TAGS.run.value,
  ...shown() });
const wait = async () => { for (let i = 0; i < 20; i++) await null; };
const set = async (id, part) => { Object.assign(TAGS[id], part); TAGS[id].fire("change"); await wait(); };
const type = async (id, text) => { TAGS[id].fire("focus"); TAGS[id].value = text; TAGS[id].fire("input");
  TAGS[id].fire("keydown", { key: "Enter" }); await wait(); };
const click = async (x, y) => { TAGS.plot.fire("mousedown", { clientX: x, clientY: y });
  page.fire("mouseup", { clientX: x, clientY: y }); await wait(); };
const come = async hash => { location.hash = hash; page.fire("popstate"); page.fire("hashchange"); await wait(); };
(async () => { const told = []; const tell = extra => told.push({ ...now(), ...extra }); await wait();
%s
  print(JSON.stringify(told)); })();
"""         # one visit to the page; tell() notes what it looks like


def made_up_resort(key, runs, areas=()):
    """A resort file on ground that rises 1 m in 5 to the north, 400 m wide and 300 m long, in the units of the files."""
    ground = [[50 * j for _ in range(17)] for j in range(13)]
    return {"key": key, "epsg": 32612, "x0": 0, "y0": 0, "base": 2000, "terrain": {"step": 25, "z": ground},
            "runs": [{"k": k, "n": n, "at": [40, -111], "kind": kind, "y": y, "raw": None, "c": c, "p": None, "f": [280, 2070],
                      "w": [], "seen": True, "drop": None, "also": None, "m": None,
                      "l": [[10 * x, 2900, 580, 10 * x, 100, 20]]} for k, n, kind, y, c, x in runs],
            "areas": [{"k": k, "n": n, "at": [40, -111], "l": [[3500, 100, 20, 3800, 100, 20, 3800, 900, 180, 3500, 100, 20]]}
                      for k, n in areas],
            "lifts": [{"k": "w90", "n": None, "t": "chair_lift", "l": [200, 100, 20, 200, 2900, 580]}]}


FILES = {
    "w1": made_up_resort("w1", [("w1", "Mine", "dev_unseen", 1, [1, 2, 1], 50), ("w2", "Shaft", "dev_unseen", 3, [1, 1, 3], 100),
                                ("w3", "Mine", "test_out", 0, [0, 0, 0], 150), ("w4", None, "held_back", None, None, 200),
                                ("w5", "Gone", "dropped", 2, None, 250), ("w6", "Glade", "unrated", None, [2, 3, 3], 300)],
                         [("w7", "Bowl")]),
    "w8": made_up_resort("w8", [("w8", "Far Out", "dev_unseen", 1, [1, 1, 1], 200)])}
KINDS = {"dev_unseen": "dev", "test_out": "test", "held_back": "", "dropped": "", "unrated": "", "area": ""}


def entry(key, label, runs, dev):
    return {"key": key, "label": label, "name": label, "region": "UT", "named": True, "lat": 40, "lon": -111, "step": 25,
            "n": len(runs.split()), "nearby": 0, "areas": 0, "dev": dev, "test": 0, "same": {"dev": [0] * 3, "test": [0] * 3},
            "others": [], "runs": runs}


INDEX = {"built": "2026-12-24T10:00:00+00:00", "snapshot": "2026-11-08T21:21:00Z", "quick": False, "opened": True, "part": False,
         "credits": ["Map data: OpenStreetMap contributors (ODbL)", "U.S. Geological Survey"],
         "classes": ["easy", "intermediate", "advanced", "expert"],
         "models": [{"name": f"candidate_{i}", "title": f"Candidate {i} (F{i})", "recommended": i == 2} for i in (1, 2, 3)],
         "kinds": {kind: {"evidence": evidence, "badge": "", "text": ""} for kind, evidence in KINDS.items()},
         "figures": [{"column": "length_m"}, {"column": "ele_max"}],
         "resorts": [entry("w8", "Beta, CO", "w8", 1), entry("w9", "Broken, CO", "w9 w10", 0),
                     entry("w1", "Alpha, UT", "w1 w2 w3 w4 w5 w6 w7", 2)]}


def visit(tmp_path, story, start="", index=INDEX, files=FILES):
    """Open the page at an address in the stand-in browser and do what the story says; what tell() noted, and the rest."""
    html = html_of()
    setup = {"IDS": re.findall(r'\bid="([^"]+)"', html), "HIDDEN": re.findall(r'\bid="([^"]+)"[^>]* hidden>', html),
             "HASH": start, "FILES": files}
    scripts = [f"const {name} = {json.dumps(value)};" for name, value in setup.items()] + [BROWSER]
    scripts += [f"window.RESORT_INDEX = {json.dumps(index)};"] if index else []
    return run_js(tmp_path, STORY % story, "\n".join([*scripts, *re.findall(r"<script>(.*?)</script>", html, re.S)]))


@needs_jsc
def test_the_page_opens_the_resort_with_most_development_runs(tmp_path):
    [seen] = visit(tmp_path, """
        tell({ legend: TAGS.legend.children.map(tag => tag.text), model: TAGS.model.value, loaded: LOADED, saved: SAVED,
               note: TAGS["exaggeration-note"].textContent, ground: TAGS["ground-note"].textContent, foot: TAGS.credits.text,
               last: DRAWN[0] });""")
    assert seen["hash"] == "#resort=w1&model=2" and seen["resort"] == "Alpha, UT" and seen["run"] == ""
    assert seen["model"] == "2" and seen["loaded"] == ["resorts/w1.js"] and seen["saved"] == [["replace", "#resort=w1&model=2"]]
    assert seen["note"] == "Heights 1x: true to scale"
    assert seen["ground"] == ("Ground drawn every 25 m; shorter steep pitches are smoothed. Judge steepness by the profile.")
    assert all(credit in seen["foot"] for credit in INDEX["credits"]) and "2026-11-08" in seen["foot"]
    words = " | ".join(seen["legend"])
    for text in ("Rated harder by one 1 development", "Rated easier by two or more 1 development", "Same rating 1 test",
                 "Nothing to compare 3 without a comparison", "Lifts 1", "Runs mapped as areas 1"):
        assert text in re.sub(r"\s+", " ", words), text
    figure = go.Figure(data=seen["last"]["data"], layout=seen["last"]["layout"])        # plotly refuses a setting it doesn't know
    assert len(figure.data) <= 14 and figure.data[0].type == "surface" and figure.layout.scene.aspectmode == "manual"
    assert {trace.type for trace in figure.data[1:]} == {"scatter3d"}
    assert figure.layout.scene.annotations[0].text == "N" and figure.layout.scene.annotations[1].text == "200 m"


@needs_jsc
@pytest.mark.parametrize("south, north, bar, mark", [
    ({}, {}, 2026.5, 2076),                                      # no gap: the ground is highest at the east end of the bar
    ({0: range(8, 17)}, {12: range(6, 11)}, 2016.42, 2071),      # a gap below the bar from 175 m on, and one at the N
    ({0: range(17)}, {12: range(17)}, 2029, 2071),               # no height in the last rows: the next one, at its highest
    ({0: range(17), 1: range(17)}, {12: range(17), 11: range(17)}, 2034, 2066)])
def test_the_scale_bar_is_level_and_the_n_is_at_the_ground(tmp_path, south, north, bar, mark):
    """Also where the ground has gaps, which is usual at its edges: heights are known only near runs and lifts."""
    resort = made_up_resort("w1", [("w1", "Mine", "dev_unseen", 1, [1, 2, 1], 50)])
    gaps = {**south, **north}                                    # row -> the columns without a height
    resort["terrain"]["z"] = [[None if i in gaps.get(j, ()) else 50 * j + 20 * i for i in range(17)] for j in range(13)]
    [seen] = visit(tmp_path, """
        tell({ bar: DRAWN[0].data.find(trace => trace.name === "Scale bar"), marks: DRAWN[0].layout.scene.annotations,
               low: DRAWN[0].layout.scene.zaxis.range[0] });""", files={"w1": resort})
    line, (letter, length) = seen["bar"], seen["marks"]
    assert line["x"] == [100, 300] and line["y"] == [12.5, 12.5] and length["text"] == "200 m"         # as long as it says
    assert line["z"] == [pytest.approx(bar + 4)] * 2 and (length["x"], length["y"], length["z"]) == (200, 12.5, line["z"][0])
    assert (letter["text"], letter["x"], letter["y"]) == ("N", 200, 300) and letter["z"] == pytest.approx(mark) != seen["low"]


@needs_jsc
def test_never_more_than_14_traces_with_one_per_colour(tmp_path):
    seen = visit(tmp_path, """
        tell(); await set("mode", { value: "official" }); tell(); await set("mode", { value: "model" }); tell();
        await set("only", { checked: true }); await type("run", "bowl");
        tell({ legend: TAGS.legend.children.map(tag => tag.text.trim().replace(/\\s+/g, " ")) });""", "#run=w1")
    assert all(len(view["names"]) <= 14 and len(view["names"]) == len(set(view["names"])) for view in seen)
    assert "Filtered out" in seen[3]["names"] and "Filtered out" not in seen[2]["names"]
    assert len({json.dumps(view["camera"]) for view in seen[:3]}) == 1 == len({view["revision"] for view in seen[:3]})
    assert seen[3]["hash"] == "#resort=w1&run=w7&model=2&mode=model&only=1"     # a run mapped only as an area can be chosen too
    assert "\u25c6 advanced 1 development" in seen[3]["legend"] and "\u25cf easy no runs" in seen[3]["legend"]        # w3 is out
    assert "Filtered out 1 test, 3 without a comparison" in seen[3]["legend"]


@needs_jsc
def test_an_address_opens_a_run_and_back_goes_back(tmp_path):
    seen = visit(tmp_path, """
        tell(); await type("resort", "beta"); tell(); await type("run", "w3"); tell();
        await come("#run=w2&mode=model&cls=3&x=2"); tell(); await come("#resort=w8");
        tell({ mode: TAGS.mode.value, saved: SAVED.map(([how]) => how), drawn: DRAWN.length });""", "#run=w2&model=1")
    assert seen[0]["hash"] == "#resort=w1&run=w2&model=1" and seen[0]["run"] == "Shaft, expert [w2]"
    assert seen[1]["hash"] == "#resort=w8&model=1" and seen[1]["resort"] == "Beta, CO" and seen[1]["run"] == ""
    assert seen[2]["resort"] == "Alpha, UT" and seen[2]["run"] == "Mine, 280 m, top 2,070 m, easy [w3]"      # of another resort
    assert seen[3]["hash"] == "#resort=w1&run=w2&model=2&mode=model&cls=3&x=2"
    assert seen[3]["aspect"]["z"] == 2 * seen[0]["aspect"]["z"]
    assert seen[4]["resort"] == "Beta, CO" and seen[4]["mode"] == "diff"
    assert seen[4]["saved"] == ["replace", "push", "push", "replace", "replace"]        # Back must not add to the history
    assert seen[4]["drawn"] == 5                                # once per step, although a browser tells of Back in two ways


@needs_jsc
def test_the_keys_of_the_boxes(tmp_path):
    """The whole list opens with the focus, although the field is not empty; Esc leaves everything as it was."""
    seen = visit(tmp_path, """
        const box = TAGS.resort, list = TAGS["resort-list"], key = async key => { box.fire("keydown", { key }); await wait(); };
        const look = () => tell({ hidden: list.hidden, items: list.children.map(tag => tag.text), box: { ...box.attributes },
          on: list.children.filter(tag => tag.attributes["aria-selected"] === "true").map(tag => tag.text) });
        box.fire("focus"); box.fire("click"); look(); box.value = "co"; box.fire("input"); look(); await key("ArrowUp"); look();
        await key("ArrowDown"); await key("ArrowDown"); look(); await key("Escape"); look(); await key("ArrowDown");
        await key("ArrowDown"); await key("Enter"); look(); document.activeElement = box; box.fire("focus"); box.selected = false;
        list.children[1].fire("click"); await wait(); look(); tell({ selected: box.selected });
        box.fire("focus"); box.value = "zzz"; box.fire("input"); look(); box.fire("blur"); look();""")
    whole, typed, up, down, escaped, entered, clicked, ready, nothing, left = seen
    assert whole["items"] == ["Beta, CO", "Alpha, UT", "Broken, CO"] and whole["hidden"] is False and whole["on"] == []
    assert whole["box"]["aria-expanded"] == "true" and typed["items"] == ["Beta, CO", "Broken, CO"]
    assert up["on"] == ["Broken, CO"] and up["box"]["aria-activedescendant"] == "resort-1"
    assert down["on"] == ["Broken, CO"]                                         # from the last to the first, and on
    assert escaped["hidden"] is True and escaped["resort"] == "Alpha, UT" and escaped["hash"] == "#resort=w1&model=2"
    assert escaped["box"]["aria-expanded"] == "false" and "aria-activedescendant" not in escaped["box"]
    assert entered["resort"] == "Beta, CO" and entered["hash"] == "#resort=w8&model=2" and entered["hidden"] is True
    assert clicked["resort"] == "Alpha, UT" and clicked["hidden"] is True
    assert ready["selected"] is True                            # so that typing replaces the name
    assert nothing["items"] == ["Nothing matches"] and left["resort"] == "Alpha, UT" and left["hidden"] is True


@needs_jsc
def test_what_goes_wrong_is_said_and_the_view_stays(tmp_path):
    seen = visit(tmp_path, """
        tell(); await type("resort", "broken"); tell({ list: TAGS["resort-list"].hidden }); await type("run", "xyz"); tell();
        await type("resort", "o"); tell({ list: TAGS["resort-list"].hidden });""", "#run=w77&resort=nonsense")
    assert "w77" in seen[0]["message"] and "No resort holds" in seen[0]["message"] and seen[0]["hash"] == "#resort=w1&model=2"
    assert "resorts/w9.js" in seen[1]["message"] and seen[1]["resort"] == "Alpha, UT" and seen[1]["hash"] == seen[0]["hash"]
    assert seen[1]["names"] == seen[0]["names"]
    assert seen[2]["hash"] == seen[0]["hash"]
    assert seen[3]["list"] is False and seen[3]["hash"] == seen[0]["hash"]      # Beta, CO and Broken, CO: the list stays open


@needs_jsc
def test_what_is_chosen_while_a_file_loads_is_not_lost(tmp_path):
    seen = visit(tmp_path, """
        type("resort", "beta"); await set("mode", { value: "official" }); tell({ mode: TAGS.mode.value });
        type("resort", "alpha"); type("resort", "beta"); await wait(); tell({ drawn: DRAWN.length });""")
    assert seen[0]["hash"] == "#resort=w8&model=2&mode=official" and seen[0]["mode"] == "official"
    assert seen[0]["resort"] == seen[1]["resort"] == "Beta, CO" and "Loading" not in seen[0]["message"] + seen[1]["message"]
    assert seen[1]["hash"] == seen[0]["hash"]                   # the answer to the choice in between came too late


@needs_jsc
def test_a_drawing_that_fails_is_said(tmp_path):
    seen = visit(tmp_path, """
        Plotly.react = () => Promise.reject(new Error("no context")); await set("mode", { value: "model" }); tell();
        Plotly.react = box => { box._fullLayout = {}; return Promise.resolve(box); };
        await set("mode", { value: "diff" }); tell();""")
    assert "no context" in seen[0]["message"] and "WebGL" in seen[1]["message"]


@needs_jsc
def test_without_the_index_the_page_says_so(tmp_path):
    [seen] = visit(tmp_path, "tell();", index=None)
    assert "resorts/index.js" in seen["message"] and "names" not in seen


@needs_jsc
def test_a_click_selects_and_a_click_on_the_ground_clears(tmp_path):
    """The picture is 800 pixels wide for 400 m of ground: the run 100 m from the west edge is at 200 pixels."""
    seen = visit(tmp_path, """
        tell(); await click(203, 300); tell(); TAGS.plot.fire("mousemove", { clientX: 301, clientY: 300 });
        tell({ tip: TAGS.tip.text, hidden: TAGS.tip.hidden }); await click(550, 300); tell();
        TAGS.plot.fire("mousemove", { clientX: 550, clientY: 300 }); tell({ hidden: TAGS.tip.hidden });
        TAGS.plot.fire("mousedown", { clientX: 203, clientY: 300 }); page.fire("mouseup", { clientX: 203, clientY: 306 });
        await wait(); tell(); await click(703, 550); tell();""")
    assert seen[1]["hash"] == "#resort=w1&run=w2&model=2" and seen[1]["run"] == "Shaft, expert [w2]"
    before, after = (view["camera"] for view in seen[:2])
    assert after["center"] != before["center"] and seen[1]["revision"] != seen[0]["revision"]
    for axis in "xyz":                                                          # the view shifts; it neither turns nor zooms
        assert after["eye"][axis] - after["center"][axis] == pytest.approx(before["eye"][axis] - before["center"][axis])
    assert "Mine" in seen[2]["tip"] and "Official rating: easy" in seen[2]["tip"] and seen[2]["hidden"] is False
    assert "Candidate 2 (F2): easy" in seen[2]["tip"]
    assert seen[3]["hash"] == "#resort=w1&model=2" and seen[3]["run"] == "" and seen[3]["camera"] == after
    assert seen[4]["hidden"] is True
    assert seen[5]["hash"] == seen[3]["hash"]                   # the button came up elsewhere: the view was turned
    assert seen[6]["run"] == "Bowl, mapped as an area [w7]"


@needs_jsc
def test_heights_and_the_way_back_to_the_whole_resort(tmp_path):
    """The run stays in the middle when the heights change, and Whole resort works after the reader turned the view."""
    seen = visit(tmp_path, """
        tell(); await type("run", "shaft"); tell(); await set("exaggeration", { value: "2" }); tell();
        TAGS.plot.layout.scene.camera = { eye: { x: 9, y: 9, z: 9 }, center: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } };
        await set("official-class", { value: "3" }); tell(); TAGS.reset.fire("click"); await wait(); tell();""")
    whole, run, high, turned, again = seen
    assert high["camera"]["center"]["z"] == pytest.approx(2 * run["camera"]["center"]["z"]) and run["camera"]["center"]["z"] != 0
    assert high["camera"]["center"]["x"] == pytest.approx(run["camera"]["center"]["x"])
    assert high["camera"]["eye"]["z"] - high["camera"]["center"]["z"] == pytest.approx(
        run["camera"]["eye"]["z"] - run["camera"]["center"]["z"])
    assert turned["camera"]["eye"] == {"x": 9, "y": 9, "z": 9} and turned["revision"] == high["revision"]
    assert again["camera"] == whole["camera"] and again["revision"] != turned["revision"] and again["run"] == ""
