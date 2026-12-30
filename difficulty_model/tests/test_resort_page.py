"""Tests of resort_page.py: the functions of the 3D page, and what the page does in a stand-in for a browser.

The scripts run in the JavaScript engine of macOS; where it is missing those tests are skipped. It has no page, so
BROWSER stands in for one, with a plotly that only keeps what it is given.

    python -m pytest difficulty_model/tests/test_resort_page.py
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_dashboard as md  # noqa: E402
import model_metrics as mm  # noqa: E402
import resort_page as rp  # noqa: E402
import resort_shapes as rs  # noqa: E402
from test_model_dashboard import contrast  # noqa: E402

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

RUNS_JS = """const R=[["w1","dev","dev",1,[2],[[100,310,590,0]]],["w2","dev","dev",1,[1],[[50,900,50,0]]],
 ["w3","dev","dev",3,[1],[[0,600,300,100]]],["w4","dev","dev",2,[1],[[0,520,450,30]]],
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
          [{dev:12,test:3,other:2},{dev:1200,test:0,other:0},{dev:0,test:0,other:0},{dev:2,test:0,dev_area:3,test_area:1,other:0}]
            .map(countWords),
          legendCounts([...R,...["unrated","held_back","dropped"].map(kind=>({kind,area:true,evidence:"",y:null,c:null}))],
            "diff",0).none]))""")
    nothing = dict.fromkeys(("dev", "test", "dev_area", "test_area", "moved", "moved_area", "other", "other_area"), 0)
    assert got[3] == nothing | {"other": 3, "other_area": 3}    # without a comparison they are counted apart as well
    assert got[0]["harder1"] == nothing | {"dev": 1, "test": 1} and got[0]["none"] == nothing | {"other": 3}
    assert got[1] == nothing | {"dev": 1, "other": 1}
    assert list(got[0]) == ["easier2", "easier1", "same", "harder1", "harder2", "none"]     # one order, whatever the runs are
    assert got[2] == ["12 development, 3 test, 2 without a comparison", "1,200 development", "no runs",
                      "2 development, 3 development (areas), 1 test (areas)"]


@needs_jsc
def test_filters(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """const kept=(only,cls)=>R.filter(r=>isKept(r,only,cls,0)).map(r=>r.k);
        print(JSON.stringify([kept(0,null).length,kept(1,null),kept(0,1),kept(1,1)]))""")
    assert got == [8, ["w1", "w3", "w4", "w8"], ["w1", "w2"], ["w1"]]       # w7 was left out, so it is no intermediate run here


# ---------------------------------------------------------------- how often a model gives the official rating

@needs_jsc
def test_counting_and_ordering(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """
        print(JSON.stringify([counts(R,0,"dev"),counts(R,0,"test"),disagreements(R,0,"dev"),disagreements(R,0,"test"),
          shareText(41,61),shareText(5,7),shareText(2114,3410)]))""")
    assert got[0] == {"n": 4, "same": 1, "harder": 1, "easier": 2, "within_one": 3, "within_two": 4}    # w5, w6 and w7 have
    assert got[1] == {"n": 1, "same": 0, "harder": 1, "easier": 0, "within_one": 1, "within_two": 1}    # nothing to compare
    assert got[2:4] == [["w3", "w1", "w4"], ["w8"]]             # two classes apart; then 31% before 45% for the official class
    assert got[4:] == ["67% (41 of 61 runs)", "5 of 7 runs", "62% (2,114 of 3,410 runs)"]


@needs_jsc
def test_the_counts_are_those_of_the_results(tmp_path):
    """The page counts by itself; the dashboard and the self-check of the data files use model_metrics.match_shares."""
    rng = np.random.default_rng(1)
    y, given = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
    table = np.zeros((4, 4), dtype=int)
    np.add.at(table, (y, given), 1)
    runs = [{"k": f"w{i}", "evidence": "dev", "y": a, "c": [None, b]} for i, (a, b) in enumerate(zip(y.tolist(), given.tolist()))]
    got = run_js(tmp_path, f"""const R={json.dumps(runs)};
        print(JSON.stringify([counts(R,1,"dev"),crossTable(R,1,"dev"),averageDifference(R,1,"dev"),crossTable(R,1,"test")]))""")
    shares = mm.match_shares(table)
    assert got[0].pop("n") == shares.pop("n") == 300 and {name: k / 300 for name, k in got[0].items()} == pytest.approx(shares)
    assert got[1] == table.tolist() and got[2] == pytest.approx((given - y).mean()) and got[3] == [[0] * 4] * 4


@needs_jsc
def test_what_a_resort_can_tell(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """
        print(JSON.stringify([averageDifference(R,0,"dev"),averageDifference(R,0,"test"),averageDifference(R,0,""),
          [[0,null],[1,1],[19,-.9],[20,.3],[20,.31],[20,-.31]].map(([n,by])=>judgement(n,by)),
          [.123,-.4,0,-.001].map(signed),[1,8].map(n=>shareText(n,n))]))""")
    assert got[:3] == [pytest.approx(-0.5), 1, None]                            # 1, 0, -2 and -1; w8 alone; nothing to compare
    none, one, few, usual, soft, hard = got[3]
    assert "nothing to compare" in none and "too few runs to judge this resort" in one and few == one and usual == ""
    assert soft == "Most differences here go one way. The resort may simply rate softer than others."   # the model is above
    assert hard == "Most differences here go one way. The resort may simply rate harder than others."
    assert got[4] == ["+0.12", "\u22120.40", "0.00", "0.00"] and got[5] == ["1 of 1 run", "100% (8 of 8 runs)"]


@needs_jsc
def test_the_list_can_be_sorted_and_stepped_through(tmp_path):
    got = run_js(tmp_path, RUNS_JS + """const F=[{column:"p90_grade_pct"}];
        R.forEach((r,i)=>{r.n=[null,"b","Run 10","Run 9"][i%4]; r.f=[[40,1,null,30][i%4]];});
        const rows=listRows(R,0,"dev",F), order=(...sort)=>sorted(rows,sort.length?sort:null).map(row=>row.key);
        const step=(run,by)=>stepped(["a","b","c"],run,by);
        print(JSON.stringify([rows[0],order(),order("name",1),order("name",-1),order("by",1),order("given",-1),
          order("steepest",1),order("steepest",-1),
          [[null,1],[null,-1],["a",1],["c",1],["a",-1],["c",-1],["x",1]].map(([run,by])=>step(run,by)),
          stepped([],null,1),stepped([],"a",-1)]))""")
    assert got[0] == {"key": "w3", "name": "Run 10", "official": 3, "model": 1, "by": -2, "given": 100, "steepest": None}
    assert got[1] == ["w3", "w1", "w4"]                         # as disagreements() has them
    assert got[2] == ["w4", "w3", "w1"] and got[3] == ["w3", "w4", "w1"]        # 9 before 10; a run without a name is always last
    assert got[4] == ["w3", "w4", "w1"] and got[5] == ["w4", "w1", "w3"]
    assert got[6] == ["w4", "w1", "w3"] and got[7] == ["w1", "w4", "w3"]        # and so is one without the figure
    assert got[8] == ["a", "c", "b", "c", "a", "b", "a"] and got[9] is None and got[10] is None         # it stops at both ends


# ---------------------------------------------------------------- what the panel says about a run

PANEL_JS = """const C=["easy","intermediate","advanced","expert"];
const r=(kind,y,c,p,more)=>({kind,y,c,p,raw:y===null?null:C[y],f:null,w:[],seen:true,drop:null,also:null,...more});
"""
UNCHECKED = ("This prediction cannot be checked: the run has no rating on the scale, and such runs may differ from the rated "
             "ones the models learned from.")


@needs_jsc
def test_how_far_a_prediction_can_be_trusted(tmp_path):
    got = run_js(tmp_path, """
        const T={line:[[{from:0.25,to:0.6,n:10,same:4},{from:0.6,to:0.7,n:3410,same:2114},{from:0.7,to:1,n:0,same:0}]],
          area:[[{from:0.25,to:1,n:8,same:4}]]};
        const r=(kind,p,c)=>({kind,c,p:p&&[p]});
        print(JSON.stringify([trustText(T,0,r("dev",[100,650,200,50],[1])),trustText(T,0,r("freeride",[0,0,300,700],[3])),
          trustText(T,0,r("test_out",[0,0,0,1000],[3])),trustText(T,0,r("held_back",null,null)),
          trustText(T,0,r("unrated",null,null)),trustText(T,0,r("dev",[600,400,0,0],[0])),
          trustText(T,0,r("dev",[599,401,0,0],[0])),
          trustText(T,0,{...r("dev",[100,650,200,50],[1]),area:true})]))""")
    assert got[:5] == ["At resorts a model had not learned from, predictions this sure matched the official rating in 62% of "
                       "3,410 runs mapped as lines.",
                       UNCHECKED, "", "", ""]
    assert "3,410" in got[5] and "40% of 10 runs" in got[6]                     # a band holds its lower limit
    assert got[7] == ("At resorts a model had not learned from, predictions this sure matched the official rating in 50% of 8 "
                      "runs mapped only as areas.")


@needs_jsc
def test_the_verdict(tmp_path):
    got = run_js(tmp_path, PANEL_JS + """
        print(JSON.stringify([r("dev",1,[2],[[100,310,590,0]]),r("test_in",3,[3],[[0,0,300,700]]),
          r("dev",3,[0],[[998,0,0,2]],{raw:"extreme"}),r("unrated",null,[2],[[0,0,1000,0]]),
          r("freeride",null,[3],[[0,0,0,1000]],{raw:"freeride"}),r("held_back",null,null,null),r("dropped",2,null,null),
          r("dropped",null,null,null),r("dropped",null,null,null,{twin:true})]
          .map(run=>verdict(run,C,0))))""")
    assert got == ["Official: Intermediate. Model: Advanced, one class harder. The model gave Intermediate 31%.",
                   "Official: Expert. Model: Expert, the same rating. The model gave Expert 70%.",
                   "Official: Expert (mapped as extreme). Model: Easy, three classes easier. The model gave Expert under 1%.",
                   "Official: none. Model: Advanced.", "Official: freeride. Model: Expert.", "",
                   "Official: Advanced. No prediction.", "No prediction.",      # of a run without a rating
                   "Official: not shown, because a run or run area in or around this resort is held back for the final test, "
                   "and this one may be a second drawing of it. No prediction."]


@needs_jsc
def test_whether_the_models_agree_and_what_a_run_can_tell(tmp_path):
    kinds = {code: {"text": text} for code, (_, _, text) in rs.KINDS.items()}
    got = run_js(tmp_path, PANEL_JS + f"""const K={json.dumps(kinds)}, W={json.dumps(rs.WARNINGS)}, D={{R05:"not in use"}};
        print(JSON.stringify([[[2,2,2],[1,2,1],[2,1,1],[0,1,2],null].map(c=>betweenModels(r("dev",1,c,null),C)),
          kindText(r("unrated",null,null,null),K,D),kindText(r("freeride",null,null,null,{{seen:false}}),K,D),
          kindText(r("dropped",1,null,null,{{drop:"R05"}}),K,D),kindText(r("held_back",null,null,null),K,D),
          warningTexts(r("dev",1,null,null,{{w:["tiny_group","mixed_rating"],also:"easy;intermediate"}}),W),
          linksOf({{k:"w12",at:[40.5,-111],m:null}}),linksOf({{k:"r7",at:[1,2],m:["r7","w8"]}})]))""")
    assert got[0] == ["All three models say Advanced.",
                      "The models disagree with each other: two say Intermediate, one says Advanced.",
                      "The models disagree with each other: two say Intermediate, one says Advanced.",
                      "The models disagree with each other: each gives another rating.", ""]
    assert got[1].startswith("OpenStreetMap has no rating") and got[1].endswith("The model trained on other runs of this resort.")
    assert got[2].startswith("Mapped as freeride") and got[2].endswith("The model never saw this resort.")
    assert got[3] == "Left out of the modeling: not in use." and got[4] == rs.KINDS["held_back"][2]
    assert got[5] == [rs.WARNINGS["tiny_group"], rs.WARNINGS["mixed_rating"] + " Ratings of the pieces: easy, intermediate."]
    page = "https://www.openstreetmap.org"
    own = {"OpenStreetMap": "way/12", "history": "way/12/history", "map": "?mlat=40.5&mlon=-111#map=16/40.5/-111"}
    assert got[6] == {"own": [{"text": text, "href": f"{page}/{path}"} for text, path in own.items()], "pieces": []}
    assert got[7]["own"][1]["href"] == f"{page}/relation/7/history"
    assert got[7]["pieces"] == [{"text": "r7", "href": f"{page}/relation/7"}, {"text": "w8", "href": f"{page}/way/8"}]


@needs_jsc
def test_figures_beside_what_is_usual(tmp_path):
    values = {"p90_grade_pct": 45.6, "slope_p90_deg": 24.26, "slope_p90_grp_rank": 0.82, "steepest_100m_grp_rank": 1,
              "grp_n_runs": 143, "length_m": 1234.5, "gladed": 1, "grooming_cat": "untagged", "dem_source": "usgs-1m",
              "dem_res_m": 1}
    figures = [{"column": column, "label": label, "unit": unit, "digits": digits}
               for column, (label, unit, digits) in rs.FIGURES.items()]
    ranges = {"p90_grade_pct": [[10, 29], [18, 44], [None, None], [36, 90]],       # as resort_viewer.usual_ranges writes them
              "slope_p90_grp_rank": [[0, 0.5], [0.25, 1], [None, None], [0.25, 1]], "dem_res_m": [[1, 5]] * 4}
    got = run_js(tmp_path, f"""const F={json.dumps(figures)}, U={json.dumps(ranges)}, V={json.dumps(values)};
        const rows=own=>Object.fromEntries(figureRows({{f:F.map(f=>own[f.column]??null)}},F,U).map(row=>[row.column,row]));
        const rank=(own,n)=>rows({{...V,slope_p90_grp_rank:own,grp_n_runs:n}}).slope_p90_grp_rank;
        const area=[[],["path_straight"]].map(w=>figureRows({{area:true,w,f:F.map(f=>V[f.column]??null)}},F,U)
          .find(row=>row.column==="length_m").label);
        print(JSON.stringify([rows(V),rows({{}}),rank(.125,8),rank(1,8),area]))""")
    rows, missing, last, first, area = got
    assert rows["length_m"]["label"] == "Length" and area == ["Length of the way down", "Length of the straight line down"]
    assert rows["p90_grade_pct"]["value"] == "46% grade (25°)" and rows["slope_p90_deg"]["value"] == "24.3°"
    assert rows["length_m"]["value"] == "1,235 m" and rows["dem_source"]["value"] == "usgs-1m"
    assert (rows["gladed"]["label"], rows["gladed"]["value"]) == ("Tagged as gladed", "yes")
    assert rows["grooming_cat"]["value"] == "no tag (unknown)" and "grp_n_runs" not in rows             # it is in the ranks
    assert rows["slope_p90_grp_rank"]["label"] == ("Steepest tenth: steeper than 81% of the 143 runs and run areas in and around "
                                                  "this resort")
    assert rows["steepest_100m_grp_rank"]["label"].startswith("Steepest 100 m: steeper than 99% of the 143 runs and run areas")
    assert last["label"].startswith("Steepest tenth: steeper than 0% of the 8 runs and run areas")       # it is the gentlest
    strip = rows["p90_grade_pct"]["strip"]
    assert strip["bars"][0] == {"from": pytest.approx(100 / 9), "to": pytest.approx(290 / 9)} and strip["bars"][2] is None
    assert strip["at"] == pytest.approx(45.6 / 0.9) and rows["length_m"]["strip"] is None
    assert rows["dem_res_m"]["strip"] is None         # how good the heights are says nothing about a run
    assert rows["p90_grade_pct"]["usual"] == ["10% grade (6°) to 29% grade (16°)", "18% grade (10°) to 44% grade (24°)",
                                              "not available", "36% grade (20°) to 90% grade (42°)"]    # never like a share
    assert rows["slope_p90_grp_rank"]["usual"] == ["0% to 50%", "25% to 100%", "not available", "25% to 100%"]
    assert [bar is None for bar in rows["slope_p90_grp_rank"]["strip"]["bars"]] == [False, False, True, False]
    assert rows["slope_p90_grp_rank"]["strip"]["at"] == pytest.approx(100 * (0.82 - 1 / 143))       # the mark stands at the
    assert (first["value"], first["strip"]["at"]) == ("88%", 87.5) and first["strip"]["bars"][1]["to"] == 100       # number that
    assert (last["value"], last["strip"]["at"]) == ("0%", 0)                                        # is shown
    assert missing["p90_grade_pct"]["value"] == "not available" == missing["slope_p90_grp_rank"]["value"]
    assert missing["p90_grade_pct"]["strip"] is None and "steeper than" not in missing["slope_p90_grp_rank"]["label"]


@needs_jsc
def test_the_notes_of_a_resort(tmp_path):
    entry_js = """const F=[{column:"dem_res_m"}], E={named:true,nearby:0,others:[]};
        const run=(kind,res=1,seen=true)=>({kind,f:[res],seen,w:[]}), guest=run=>({...run,w:["nearby"]});
        const area=(kind,res,seen)=>({...run(kind,res,seen),area:true});
        const say=(entry,runs)=>notesOf({...E,...entry},runs,F);"""
    got = run_js(tmp_path, entry_js + """
        print(JSON.stringify([say({},[run("dev")]),say({},[run("dev",30),run("unrated",30),run("dev")]),
          say({},[run("dev",30),run("dev")]),
          say({named:false,label:"Near Mount X, UT"},[run("pretend_test"),run("held_back")]),
          say({named:false,label:"Runs near 45.12, -110.50"},[]),
          say({others:["Brighton Resort, UT","Solitude, UT"]},[...Array(12).fill(guest(run("held_back"))),run("unrated"),
            run("freeride"),run("freeride"),run("dropped"),run("test_in"),...Array(3).fill(area("dev"))]),
          say({},[guest(run("held_back")),run("test_out"),run("test_in")]),say({},[run("held_back",1,false)]),
          say({},[run("dev"),area("held_back",30)]),
          say({},[run("test_in"),run("test_in"),area("test_in"),run("unrated"),area("unrated"),area("unrated"),
            guest(area("freeride")),area("dropped")]),
          say({},[run("dev"),area("held_back",1,false)])]
          .map(notes=>notes.map(note=>(note.banner?"! ":"")+note.text))))""")
    ground = "Where the ground is cut away, no heights were fetched; it is not flat."
    coarse = "! Most runs here rest at least partly on heights that are 30 m apart: short steep pitches are missing."
    assert got[0] == got[2] == [ground] and got[1] == [coarse, ground, "1 run has no official rating."]
    held = "1 run is kept for the final test: its rating and predictions are held back."
    assert got[3] == [ground, held, "No resort name in OpenStreetMap; called after a mapped place nearby."]     # a known resort
    assert got[4] == [ground, "No resort name in OpenStreetMap; called after its position."]
    assert got[5] == [
        "! 1 run here belongs to the final test. Look, but do not tune the model from what you see here.", ground,
        "12 runs are kept for the final test: their ratings and predictions are held back.",
        "The model compares a run with all runs and run areas of these resorts together: this resort; Brighton Resort, UT; "
        "Solitude, UT.",
        "1 run has no official rating.", "2 runs are mapped as freeride, which is not a step on the scale.",
        "1 run is left out of the modeling; choose it to see why.",
        "3 runs are mapped only as areas. They are drawn as outlines and counted apart from the lines.",
        "12 runs have no resort name in OpenStreetMap and are shown here because this is the nearest resort."]
    assert got[6][0].startswith("! 2 runs here belong to the final test.")
    assert got[6][2:] == [held, "1 run has no resort name in OpenStreetMap and is shown here because this is the nearest resort."]
    look = "Look, but do not tune the model from what you see here."
    assert got[7] == [f"! 1 run here belongs to the final test. {look}", ground, held]          # a resort that no model saw
    one = "1 run is mapped only as an area. It is drawn as an outline and counted apart from the lines."
    held = "1 run area is kept for the final test: its rating and predictions are held back."
    assert got[8] == [ground, held, one]                        # and it does not make most runs coarse
    assert got[9] == [
        f"! 2 runs and 1 run area here belong to the final test. {look}", ground, "1 run has no official rating.",
        "2 run areas have no official rating.", "1 run area is mapped as freeride, which is not a step on the scale.",
        "1 run area is left out of the modeling; choose it to see why.",
        "5 runs are mapped only as areas. They are drawn as outlines and counted apart from the lines.",
        "1 run area has no resort name in OpenStreetMap and is shown here because this is the nearest resort."]
    assert got[10] == [f"! 1 run area here belongs to the final test. {look}", ground, held, one]


# ---------------------------------------------------------------- runs as if they lay at another resort

MOVED_JS = PANEL_JS + """const T="Killington, VT", M="Candidate 3 (F5)";
const away=(k,kind,y,here,c,p,more)=>({...r(kind,y,[c],[p],more),k,n:k,here:{c:[here],p:[[0,0,0,0]]},
  evidence:more&&more.area?"moved_area":"moved"});
const R=[away("w1","dev",0,1,2,[100,300,590,10]),away("w2","test_out",3,2,2,[0,100,800,100]),
  away("w3","unrated",null,3,1,[0,600,300,100]),away("w4","freeride",null,3,2,[0,0,700,300],{raw:"freeride"}),
  away("w5","dev",0,1,0,[900,100,0,0],{area:true}),{...r("dropped",2,null,null),k:"w6",evidence:""}];
"""


@needs_jsc
def test_moved_runs_are_compared_with_their_rating_here(tmp_path):
    got = run_js(tmp_path, MOVED_JS + """
        print(JSON.stringify([R.map(run=>difference(run,0)),counts(R,0,"moved"),counts(R,0,"moved_area"),
          crossTable(R,0,"moved"),averageDifference(R,0,"moved"),disagreements(R,0,"moved"),listRows(R,0,"moved",[]),
          legendCounts(R,"diff",0),R.map(run=>groupOf(run,"official",0)),countWords(evidenceCounts(R)),
          R.filter(run=>isKept(run,1,null,0)).map(run=>run.k)]))""")
    assert got[0] == [1, 0, -2, -1, -1, None]
    assert got[1] == {"n": 4, "same": 1, "harder": 1, "easier": 2, "within_one": 3, "within_two": 4} and got[2]["easier"] == 1
    assert got[3] == [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 1, 1, 0]] and got[4] == -0.5       # a row per class here
    assert got[5] == ["w3", "w1", "w4"]                         # both by one class: here got 30% each there, so in their order
    assert got[6][0] == {"key": "w3", "name": "w3", "official": 3, "model": 1, "by": -2, "given": 100, "steepest": None}
    assert got[7]["harder1"]["moved"] == 1 and got[7]["easier1"] == got[7]["easier1"] | {"moved": 1, "moved_area": 1}
    assert got[8] == ["c0", "c3", "none", "none", "c0", "none"]         # the official rating stays what it is
    assert got[9] == "4 rated there, 1 rated there (areas), 1 without a comparison" and got[10] == ["w1", "w3", "w4", "w5"]


@needs_jsc
def test_the_texts_of_a_moved_run(tmp_path):
    kinds = {code: {"text": text} for code, (_, _, text) in rs.KINDS.items()}
    got = run_js(tmp_path, MOVED_JS + f"""const K={json.dumps(kinds)}, W={json.dumps(rs.WARNINGS)}, D={{R05:"not in use"}};
        const trust={{line:[[]],area:[[]]}};
        R[5].drop="R05"; R[0].w=["tiny_group"];
        print(JSON.stringify([R.map(run=>verdict(run,C,0,T,M)),R.map(run=>kindText(run,K,D)),R.map(run=>aboutRun(run,C,0,M,T)),
          R.map(run=>trustText(trust,0,run,T)),warningTexts(R[0],W),warningTexts({{...R[0],here:undefined}},W),
          verdict({{...r("held_back",null,null,null)}},C,0,T,M)]))""")
    verdicts, kind, about, trust, small, tiny, held = got
    assert verdicts == [
        "Official: Easy. Candidate 3 (F5) at Killington, VT: Advanced, one class harder than here (Intermediate).",
        "Official: Expert. Candidate 3 (F5) at Killington, VT: Advanced, the same rating as here.",
        "Official: none. Candidate 3 (F5) at Killington, VT: Intermediate, two classes easier than here (Expert).",
        "Official: freeride. Candidate 3 (F5) at Killington, VT: Advanced, one class easier than here (Expert).",
        "Official: Easy. Candidate 3 (F5) at Killington, VT: Easy, one class easier than here (Intermediate).",
        "Official: Advanced. No prediction."]
    both = "Rated by the finished model, as while the field is empty."
    assert kind[1] == kind[2] == f"{both} It was not trained on this run."
    assert kind[0] == f"{both} It was trained on this run."
    assert kind[5] == "Left out of the modeling: not in use."
    assert about[0] == ["w1", "Official rating: easy", "Candidate 3 (F5) at Killington, VT: advanced", "Here: intermediate"]
    assert about[2][1:] == ["Official rating: none", "Candidate 3 (F5) at Killington, VT: intermediate", "Here: expert"]
    assert about[4][1] == "Mapped as an area" and about[5][1:] == ["Left out of the modeling"]
    assert trust == ["Nobody rated this run at Killington, VT, so this cannot be checked."] * 5 + [""]
    assert small == ["No comparison with other runs: too few runs there."] and tiny == [rs.WARNINGS["tiny_group"]] and held == ""


@needs_jsc
def test_only_the_models_with_a_rating_are_compared_with_each_other(tmp_path):
    got = run_js(tmp_path, MOVED_JS + """
        print(JSON.stringify([[2,2,null],[null,1,0],[null,1,null],[null,null,null]]
          .map(c=>betweenModels({...R[0],c},C))))""")
    assert got == ["Both models say Advanced.", "The models disagree with each other: one says Easy, one says Intermediate.", "", ""]


@needs_jsc
def test_the_notes_name_the_resorts_the_runs_are_compared_with(tmp_path):
    got = run_js(tmp_path, """const F=[], E={named:true,nearby:0,others:["Brighton, UT"],label:"Alta, UT"};
        const say=(other,few)=>notesOf(E,[],F,other,few).map(note=>note.text), P={label:"Killington, VT",others:["Pico, VT"]};
        print(JSON.stringify([say(),say(P),say({label:"Stowe, VT",others:[]}),say({label:"Stowe, VT",others:[]},true),
          say(P,true)]))""")
    words = "The model compares a run with all runs and run areas of these resorts together: "
    assert words + "this resort; Brighton, UT." in got[0] and words + "Killington, VT; Pico, VT." in got[1]
    assert "The model compares a run with all runs and run areas of Stowe, VT." in got[2]
    assert not any("this resort" in text or "Brighton" in text for text in got[1] + got[2])
    assert not any("compares" in text for text in got[3] + got[4])          # with too few runs there it compares with none


# ---------------------------------------------------------------- the height profile

@needs_jsc
def test_profile_and_steepness_bands(tmp_path):
    got = run_js(tmp_path, """const P=profileOf({l:[[0,0,100,30,40,50,30,80,60],[0,0,40,0,10,40]]});
        print(JSON.stringify([P.map(part=>part.map(s=>[s.from,s.to,Math.round(s.degrees*10)/10,bandOf(s.degrees)])),
          [9.9,10,39.9,40,90].map(bandOf),
          [[[0,0,100,30,40,50]],[]].map(path=>profileOf({area:true,l:[[0,0,0,9,9,9]],path}).map(part=>part.map(s=>s.to)))]))""")
    assert got[2] == [[[50]], []]                               # of an area its way down and never its outline, if it has one
    assert got[:2] == [[[[0, 50, 45, 4], [50, 90, -14, -1]], [[90, 100, 0, 0]]], [0, 1, 3, 4, 4]]
    # 50 m along and 50 m down; then a climb

@needs_jsc
def test_what_is_drawn_of_a_profile(tmp_path):
    got = run_js(tmp_path, """const P=profileOf({l:[[0,0,100,30,40,50,30,40,49,60,80,0,60,120,10],[0,0,40,0,10,40]]});
        const D=profileShapes(P,8,-5);
        print(JSON.stringify([profileSize(P),bandLengths(P),D.areas,D.line.x.indexOf(null),D.line.x.length,
          D.line.steps[0].degrees,D.ticks,D.end,profileShapes(profileOf({l:[[0,0,5,0,0,4]]}),8,0).areas]))""")
    assert got[0] == {"length": 150, "low": 0, "high": 100}
    assert got[1] == [10, 0, 0, 0, 100, 40]                     # metres per band, and last those that climb
    steep, climb, flat = (next(area for area in got[2] if area["band"] == band) for band in (4, -1, 0))
    assert steep["x"] == [0, 0, 50, 100, 100, None] and steep["y"] == [-5, 100, 50, 0, -5, None]        # two stretches, one shape
    assert climb["x"] == [100, 100, 140, 140, None] and climb["y"] == [-5, 0, 10, -5, None]
    assert flat["x"] == [148, 148, 158, 158, None]              # the second part stands apart, by 8 m more than it lies on
    assert 140 < got[3] < 160 and got[4] > got[3] and got[5] == pytest.approx(45)       # a point per metre, so that hovering hits
    assert got[6] == {"at": [0, 50, 100, 158], "text": ["0 m", "50 m", "100 m", "150 m"]} and got[7] == 158
    assert got[8] == []                                         # two vertices at one place make no stretch


@needs_jsc
def test_the_scale_of_a_profile(tmp_path):
    """Heights are drawn larger than distances as far as the picture allows, but not more than 5 times and never smaller."""
    got = run_js(tmp_path, """const size=(length,drop)=>({length,low:0,high:drop});
        print(JSON.stringify([[400,100],[4000,200],[1000,3],[1000,0],[100,80]]
          .map(([length,drop])=>profileRatio(size(length,drop),350,170)).concat([1,2.5].map(scaleText),
            [24.4,-3.2,0,.4,-.4,-.9,-1].map(steepText),[437,2160,90].map(distances))))""")
    assert got[:5] == [1.5, 5, 5, 5, 1]                         # 1.94 would fit; 9.7; a flat run stays flat; a level one; 0.6
    assert got[5:7] == ["Heights and distances are drawn to the same scale.",
                        "Heights are drawn 2.5 times as large as distances."]
    assert got[7:11] == ["24° down", "climbs 3°", "level", "level"]
    assert got[11:14] == ["climbs under 1 degree", "climbs under 1 degree", "climbs 1°"]        # the picture stripes every climb
    assert got[14:] == [[0, 100, 200, 300, 400], [0, 500, 1000, 1500, 2000], [0, 20, 40, 60, 80]]


# ---------------------------------------------------------------- the ground and what lies on it

@needs_jsc
def test_a_loaded_file_is_in_metres(tmp_path):
    got = run_js(tmp_path, """
        const F={x0:500000,y0:4800000,base:2000,terrain:{step:10,z:[0,1,2,3].map(j=>[0,1,2,3].map(i=>1000+30*i-20*j))},
         runs:[{k:"w1",kind:"test_in",l:[[120,170,1002,300,0,1090]]}],
         areas:[{k:"w8",kind:"test_in",y:1,c:[2],p:[[0,400,600,0]],l:[[0,0,1000,300,0,1090]],path:[[0,0,1090,300,0,1000]]},
                {k:"w7",kind:"unrated",y:null,c:null,p:null,l:[[0,0,1000,300,0,1090]],path:[]}],
         lifts:[{k:"w9",l:[0,0,1000,300,300,1030]}]};
        F.terrain.z[3][3]=null; const M=toMetres(F,{test_in:{evidence:"test"},unrated:{evidence:""}});
        print(JSON.stringify([M.step,M.z[0][1],M.z[3][3],M.runs[0].l,M.areas[0].l,M.lifts[0].l,surfaceAt(M,12,17),
          shade(M.z,M.step)[1][1],M.runs[0].evidence,["diff","official","model"].map(mode=>groupOf(M.areas[0],mode,0)),
          M.areas.map(a=>[a.area,a.evidence,a.path]),M.runs[0].area??null]))""")
    assert got[:3] == [10, 2103, None]
    assert got[3] == [[12, 17, pytest.approx(2100.2), 30, 0, 2109]] and got[4] == [[0, 0, 2100, 30, 0, 2109]]
    assert got[5] == [0, 0, 2100, 30, 30, 2103]
    assert got[6] == pytest.approx(2100.2) and got[7] == pytest.approx(0.9004, abs=1e-4)    # the vertex lies on the drawn ground
    assert got[8:10] == ["test", ["harder1", "c1", "c2"]]       # an area has the colours of a line and evidence of its own
    assert got[10] == [[True, "test_area", [[0, 0, 2109, 30, 0, 2100]]], [True, "", []]] and got[11] is None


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


@needs_jsc
def test_a_camera_too_near_to_its_centre_or_below_it_is_turned_to_the_side_of_home(tmp_path):
    """An eye nearer than MIN_LOOK, or below the centre, gives no direction: that of home() counts.

    The wheel gets there: it stops with the eye 0.01 from its centre, and the eye can then lie below the centre.
    """
    got = run_js(tmp_path, """const G={x:[0,4000],y:[0,4000],z:[0,1000]}, run={x:[1000,1000],y:[1000,3000],z:[0,400]};
        const C={x:.5,y:-.25,z:.125}, TO={x:-1,y:1,z:.5}, camera=(...by)=>({up:{x:0,y:0,z:1},center:C,
          eye:{x:C.x+by[0],y:C.y+by[1],z:C.z+by[2]}});
        const about=({eye,center})=>{ const by=["x","y","z"].map(axis=>eye[axis]-center[axis]), far=Math.hypot(...by);
          return {far,from:far?by.map(part=>part/far):by,center}; };
        print(JSON.stringify([about(home()),MIN_LOOK,[[0,0,-.008],[0,0,0],[0,.01,.01],[1,0,-1],[0,-.03,.04],[2,0,0],[0,0,1]]
          .map(by=>[moved(camera(...by),TO),closeUp(camera(...by),run,G,1)].map(about))]))""")
    home, least, cameras = got
    below, on, near, under, close, level, above = cameras
    assert 0.008 < least < 0.25 and home["from"][2] > 0.5       # 0.25: as near as the page itself goes to a run
    for shift, go_there in (below, on, near, under):
        assert shift["from"] == pytest.approx(home["from"]) and go_there["from"] == pytest.approx(home["from"])
    for own, (shift, go_there) in (([0, -0.6, 0.8], close), ([1, 0, 0], level), ([0, 0, 1], above)):
        assert shift["from"] == pytest.approx(own) and go_there["from"] == pytest.approx(own)       # any other one keeps its side
    assert [shift["far"] for shift, _ in cameras] == pytest.approx([least, least, least, 2 ** 0.5, 0.05, 2, 1])
    assert all(go_there["far"] == pytest.approx(1.6) for _, go_there in cameras)        # the run fills the view as ever
    assert all(shift["center"] == {"x": -1, "y": 1, "z": 0.5} for shift, _ in cameras)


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
    assert got == [None, ["w1", "w2"], "w2", "w3", "w4", None, 5, ["w2", "w5"]]     # two match "heavenly": pick takes neither


@needs_jsc
def test_return_means_the_first_of_the_list_in_both_fields(tmp_path):
    """Unless the text is an id or a whole label. One without a letter or a digit finds everything and means nothing."""
    got = run_js(tmp_path, """
        const E=["Heavenly Hill, NY","Heavenly Mountain Resort, CA","Mont Orford, QC","Big Heavenly, CA","Big 2, CA"]
          .map((label,i)=>({key:"w"+(i+1),label}));
        const means=(text,items=E)=>{ const item=meantItem(text,items); return item&&item.key; };
        print(JSON.stringify([["","  ","--"].map(text=>[means(text),means(text,[E[0]]),matches(text,E).length]),means("orford"),
          ["heavenly","ca","big"].map(text=>[means(text),matches(text,E)[0].key]),means("nowhere"),
          ["w3","2","heavenly mountain resort, ca"].map(text=>means(text)),means("heavenly",[]),
          runMeant("heavenly",E,new Map()),runMeant("--",[E[0]],new Map())]))""")
    assert got[0] == [[None, None, 5]] * 3 and got[1] == "w3"       # also with a single resort on the page
    assert got[2] == [["w1", "w1"], ["w2", "w2"], ["w4", "w4"]] and got[3] is None
    assert got[4] == ["w3", "w2", "w2"] and got[5] is None and got[6:] == ["w1", None]


@needs_jsc
def test_the_item_that_is_called_exactly_so_comes_first(tmp_path):
    """Before those that only start with the text; the name is the label up to its first comma."""
    got = run_js(tmp_path, """
        const R=[["w1","Bowl"],["w2","Bowl Run"],["w3","Sunrise"],["w4","Sunrise Bowl"],["w5","Sunrise"]]
          .map(([k,n])=>({k,n,y:0,kind:"dev",f:[640]})), C=["easy","intermediate","advanced","expert"];
        const L=inOrder(runLabels(R,[{column:"length_m"}],C)), E=["Alta Sierra, CA","Alta, UT","Mount Alta, ID"]
          .map((label,i)=>({key:"w"+(i+1),label})), keys=(text,items)=>matches(text,items).map(item=>item.key);
        print(JSON.stringify([L.map(item=>item.key),
          ["Bowl","sunrise"," SUNRISE!","sun","bowl run","","w4"].map(text=>keys(text,L)),
          ["bowl","Sunrise","sun"].map(text=>runMeant(text,L,new Map())),["alta","alt","alta sierra","alta ca",""]
          .map(text=>keys(text,E)),["alta","Alta Sierra"].map(text=>meantItem(text,E).label)]))""")
    order = ["w2", "w1", "w4", "w3", "w5"]                              # "Bowl Run, easy" stands before "Bowl, easy"
    assert got[0] == order
    assert got[1] == [["w1", "w2", "w4"], ["w3", "w5", "w4"], ["w3", "w5", "w4"], ["w4", "w3", "w5"], ["w2"], order, ["w4"]]
    assert got[2] == ["w1", "w3", "w4"]
    assert got[3] == [["w2", "w1", "w3"], ["w1", "w2", "w3"], ["w1"], ["w1"], ["w1", "w2", "w3"]]
    assert got[4] == ["Alta, UT", "Alta Sierra, CA"]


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
        const R=[["w1","Lower Mine",1,"dev",[900,2300]],["w22","Lower Mine",2,"dev",[640,2310]],
                 ["w2",null,null,"held_back",[640,2310]],["w5","Easy Rider",0,"test_out",[1200,2000]],
                 ["r4","Bowl",3,"dev",[300,2200],true]]
          .map(([k,n,y,kind,f,area])=>({k,n,y,kind,f,area}));
        const L=runLabels(R,F,C),key=e=>e&&e.key;
        print(JSON.stringify([L.map(e=>e.label),key(pick("w2",L)),key(pick("22",L)),key(pick("lower mine",L)),
          key(pick("rider",L)),key(pick("unnamed",L)),inOrder(L).map(key)]))""")
    assert got == [["Lower Mine, 900 m, top 2,300 m, intermediate [w1]", "Lower Mine, 640 m, top 2,310 m, advanced [w22]",
                    "Unnamed, 640 m, top 2,310 m, rating held back [w2]", "Easy Rider, easy [w5]",
                    "Bowl, area, expert [r4]"],
                   "w2", "w22", None, "w5", "w2", ["r4", "w5", "w22", "w1", "w2"]]          # by name, those without one last


@needs_jsc
def test_a_run_is_found_by_its_name_and_its_id_only(tmp_path):
    """The label also has the length and the rating, but "ba" does not mean every run with "rating held back"."""
    got = run_js(tmp_path, """
        const F=[{column:"length_m"},{column:"ele_max"}],C=["easy","intermediate","advanced","expert"];
        const R=[["w31","Angel Dust",null,"held_back"],["w7","Back Bowl",3,"dev"],["w8",null,null,"unrated"],
                 ["w9","Easy Rider",1,"dev"]].map(([k,n,y,kind])=>({k,n,y,kind,f:[640,2310]}));
        const L=inOrder(runLabels(R,F,C)),keys=text=>matches(text,L).map(e=>e.key);
        print(JSON.stringify([["held","ba","ang","dust","w31","31","expert","easy","rating","640","unnamed","dust 31"].map(keys),
          L.map(e=>pick(e.label,L).key),L[0].label]))""")
    assert got[0] == [[], ["w7"], ["w31"], ["w31"], ["w31"], ["w31"], [], ["w9"], [], [], ["w8"], ["w31"]]
    assert got[1] == ["w31", "w7", "w9", "w8"]                  # the whole label, as the field has it, still means its run
    assert got[2] == "Angel Dust, rating held back [w31]"       # and the list still says it


@needs_jsc
def test_a_run_id_works_for_a_run_of_any_resort(tmp_path):
    """And it means that run, even where the same figures stand inside the id of a run of this resort."""
    got = run_js(tmp_path, """const L=[{key:"w51234",label:"Mine [w51234]"}], K=new Map([["w51234",0],["w1234",0],["r77",0]]);
        print(JSON.stringify(["w1234","1234","R77"," 77 ","mine","w999",""].map(text=>runMeant(text,L,K))))""")
    assert got == ["w1234", "w1234", "r77", "r77", "w51234", None, None]


@needs_jsc
def test_of_several_runs_the_first_of_the_list_is_meant(tmp_path):
    """But an id means its own run, and a text without a letter or a digit, for which the list has every run, means none."""
    got = run_js(tmp_path, """const K=new Map([["w9",0]]), L=[["w1","Gold Dust"],["w2","Dusty Descent"],["w31","Dust"],
          ["w3","Angel Dust"]].map(([key,name])=>({key,label:`${name}, easy [${key}]`,words:`${name} ${key}`}));
        print(JSON.stringify([["dust","DUST ","gold","3","31","9","nowhere","","  ","--"].map(text=>runMeant(text,L,K)),
          matches("dust",L).map(e=>e.key),matches("--",L).length]))""")
    assert got[1] == ["w31", "w2", "w1", "w3"] and got[2] == 4                  # "Dust" itself before "Dusty Descent"
    assert got[0] == ["w31", "w31", "w1", "w3", "w31", "w9", None, None, None, None]


@needs_jsc
def test_what_moving_over_a_run_shows(tmp_path):
    got = run_js(tmp_path, """const C=["easy","intermediate","advanced","expert"], T="Candidate 2 (F5)";
        const run=(n,kind,y,c)=>aboutRun({n,kind,y,c},C,1,T);
        print(JSON.stringify([run("Mine","dev",1,[0,2,0]),run(null,"held_back",null,null),run("X","unrated",null,[0,3,0]),
          run("Y","dropped",2,null),aboutRun({n:"Z",kind:"dev",y:3,c:[3,2,3],area:true},C,1,T)]))""")
    assert got == [["Mine", "Official rating: intermediate", "Candidate 2 (F5): advanced"],
                   ["Unnamed", "Official rating: held back"],
                   ["X", "Official rating: none", "Candidate 2 (F5): expert"], ["Y", "Left out of the modeling"],
                   ["Z", "Mapped as an area", "Official rating: expert", "Candidate 2 (F5): advanced"]]


# ---------------------------------------------------------------- the address

@needs_jsc
def test_address(tmp_path):
    got = run_js(tmp_path, """const s={resort:"w1",run:"w9",model:3,mode:"diff",only:1,cls:2,x:1.5,as:"w5"};
        print(JSON.stringify([readHash(writeHash(s)),readHash("#run=w9").run,readHash("#mode=nonsense").mode,readHash("#x=7").x,
          readHash("#run=w9").model,readHash("#model=9").model]))""")
    assert got == [{"resort": "w1", "run": "w9", "model": 3, "mode": "diff", "only": 1, "cls": 2, "x": 1.5, "as": "w5"},
                   "w9", "diff", 1, None, None]


@needs_jsc
def test_the_address_leaves_out_what_is_not_set(tmp_path):
    got = run_js(tmp_path, """
        print(JSON.stringify([readHash(""),writeHash(readHash("")),writeHash({...readHash(""),run:"w9",model:2,cls:0}),
          readHash("#cls=0&only=0").cls,readHash("#run=%E0%A4%A&resort=a%20b"),readHash("#run=").run]))""")
    empty = {"resort": None, "run": None, "model": None, "mode": "diff", "only": 0, "cls": None, "x": 1, "as": None}
    assert got == [empty, "#", "#run=w9&model=2&cls=0", 0, {**empty, "run": "%E0%A4%A", "resort": "a b"}, None]


# ---------------------------------------------------------------- the page

SCRIPTS = "\n".join([md.THEME_JS, rp.LOGIC_JS, rp.PAGE_JS])      # together, as on the page: they share one scope


def names_used_twice(scripts):
    """The names that more than one function, const or let has at the start of a line."""
    names = re.findall(r"^(?:(?:async )?function\*?|const|let) ([\w$]+)", scripts, re.M)
    return sorted(name for name, times in Counter(names).items() if times > 1)


@needs_jsc
def test_scripts_have_no_syntax_errors(tmp_path):
    (tmp_path / "s.js").write_text(SCRIPTS)
    done = subprocess.run([JSC, "-e", f'checkSyntax("{tmp_path / "s.js"}")'], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_no_name_is_used_twice():
    """The engine refuses a const or let that is used twice, but of two functions of one name it takes the later one."""
    assert names_used_twice(SCRIPTS) == []
    more = ["function percent(share) {}", "async function show() {}", "const LIFT_M = 5;", "let view = null;", "let LIFT_M = 6;"]
    assert names_used_twice("\n".join([SCRIPTS, *more])) == ["LIFT_M", "percent", "show", "view"]
    assert names_used_twice("function a() {\n  const b = 1;\n}\nfunction c() {\n  const b = 2;\n}") == []     # not in one scope


COLORS = {"classes": md.GROUND_CLASS_COLORS, "differences": md.DIFFERENCE_COLORS, "bands": md.BAND_COLORS,
          "signs": md.CLASS_SIGNS}
FREEZE = "Models frozen 2026-12-23, 1a2b3c4d. The test sets have not been opened yet."
CONTROLS = ("resort", "resort-list", "as", "as-list", "as-note", "run", "run-list", "mode", "model", "only", "official-class", "exaggeration",
            "exaggeration-note", "reset", "plot", "legend", "message", "learned-note")


def html_of(folder="resorts", quick=False):
    return rp.page_html("/* plotly.js v0 */", md.PAGE_CSS, md.THEME_JS, md.top_bar("resorts"), FREEZE, COLORS, folder, quick)


def test_the_page_has_every_control_and_loads_nothing_from_the_network():
    html = html_of(quick=True)
    for name in CONTROLS:
        assert f'id="{name}"' in html
    assert "<datalist" not in html and html.count('role="combobox"') == html.count('role="listbox"') == 3
    assert re.findall(r'<script[^>]+src="([^"]+)"', html) == ["resorts/index.js"] and FREEZE in html
    assert md.THEME_JS in html[:html.index("</head>")]
    assert "smoke test, not results" in html and "smoke test, not results" not in html_of()
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert not re.search(r'<(img|link|iframe)\b[^>]*(src|href)="(https?:)?//', html)
    assert re.search(r'<option value="1" selected>', html[html.index('id="exaggeration"'):])
    assert all(color in html for color in (*md.GROUND_CLASS_COLORS, *md.DIFFERENCE_COLORS.values(),
                                           *md.BAND_COLORS["light"], *md.BAND_COLORS["dark"]))


def test_the_page_has_the_panel_and_its_notes():
    html = html_of()
    assert all(f'id="{name}"' in html for name in ("panel", "profile", "tiles", "evidence", "list", "note"))
    for words in ("no heights were fetched", "do not tune the model", "kept for the final test", "too few runs to judge",
                  "What this run looks like", "compares a run with all runs and run areas of these resorts together",
                  "The model never saw this resort", "The model trained on other runs of this resort"):
        assert words in html
    assert ("Harder (higher) = the most probable class of the model is above the official rating; easier (lower) = below it. "
            "Within 1 and within 2 include the runs rated the same.") in re.sub(r"\s+", " ", html)


def test_the_page_says_what_it_counts():
    """Lines and areas apart, and those of the dashboard together, so a reader must know why the shares differ."""
    html = re.sub(r"\s+", " ", html_of())
    assert ("Runs mapped as lines and runs mapped only as areas are counted apart: choose above which of them the shares, the "
            "table and the list below are about. An area with a run line inside is not on this page, nor is one far from "
            "every run line. The dashboard counts all lines and areas together, so its shares differ from these.") in html
    texts = " ".join([html, *(text for _, _, text in rs.KINDS.values()), *(label for label, _, _ in rs.FIGURES.values())])
    assert not re.search("rate lines|only rate|rate only", texts) and "among the runs around" not in texts
    assert "predictions of lines only" not in texts and "area" not in rs.KINDS         # an area has the kinds of a line


def test_the_page_holds_no_control_character_and_the_sorted_column_an_arrow():
    """A backslash that Python took for its own once left such a character in the style."""
    html = html_of(quick=True)
    assert sorted({character for character in html if character < " "} - {"\n", "\t"}) == []
    assert r'[aria-sort="ascending"] button::after { content: " \25B2"; }' in html              # the browser makes them of these
    assert r'[aria-sort="descending"] button::after { content: " \25BC"; }' in html


def test_the_style_of_the_panel_and_the_view():
    html = html_of()
    assert "#panel th { position: static; }" in html            # else the strips slide over the heading of their column
    assert "click the view first, then scroll to zoom. Esc clears the choice.</p>" in re.sub(r"\s+", " ", html)


def test_the_focus_ring_of_the_view_shows_on_every_side_in_both_themes():
    """Above and beside the view is the page, below it the legend, which is light in both themes, and inside is the sky."""
    html = html_of()
    [rule] = re.findall(r"#plot:focus-visible {([^}]+)}", html)
    outline, offset, shadow = (re.search(pattern, rule) for pattern in (
        r"outline: (\d+)px solid (#\w{6});", r"outline-offset: (\d+)px;", r"box-shadow: 0 0 0 (\d+)px (#\w{6});"))
    assert '<div id="plot" tabindex="0"' in html and int(offset[1]) == int(shadow[1]) >= 2 <= int(outline[1])
    pages = [re.search(r"--page: (#\w{6})", css)[1] for css in (md.PAGE_CSS, md.DARK_THEME)]          # light and dark
    for ground in (*pages, rp.SCENE["lit"], rp.SCENE["sky"]):
        assert max(contrast(color, ground) for color in (outline[2], shadow[2])) >= 4.5, ground
    assert contrast(shadow[2], rp.SCENE["sky"]) >= 4.5          # the inner one also where only the sky is beside it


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
  constructor(name, kind = name) { Object.assign(this, { name, tagName: kind.toUpperCase(), children: [], heard: {}, style: {},
    dataset: {}, attributes: {}, how: {}, hidden: false, value: "", checked: false, textContent: "", className: "" }); }
  append(...tags) { this.children.push(...tags); for (const tag of tags) if (tag.name === "script") load(tag); }
  replaceChildren(...tags) { this.children = []; this.append(...tags); }
  remove() {}
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener(name, act, how) { (this.heard[name] = this.heard[name] || []).push(act); this.how[name] = how; }
  fire(name, event = {}) {
    for (const act of this.heard[name] || []) act({ preventDefault() {}, target: this, buttons: 0, button: 0, ...event }); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; }
  querySelector() { return this; }
  contains() { return true; }
  scrollIntoView() {}
  select() { this.selected = true; }
  blur() { this.fire("blur"); }
  focus() { const before = document.activeElement; if (before === this) return;
    document.activeElement = this; if (before) before.fire("blur"); this.fire("focus"); }
  get text() { return [this.textContent, ...this.children.map(tag => tag.text)].join(" ").replace(/\\s+/g, " ").trim(); }
  all(kind) { return [this, ...this.children.flatMap(tag => tag.all(""))].filter(tag => ` ${tag.className} `.includes(kind)); }
}
const TAGS = Object.fromEntries(IDS.map(([kind, id]) => [id, new Tag(id, kind)]));
const page = new Tag("window"), root = new Tag("html"), told_all = new Tag("document");       // where events are listened to
for (const id of HIDDEN) TAGS[id].hidden = true;
const SAVED = [], DRAWN = [], LOADED = [], PROFILES = [];
globalThis.document = { documentElement: root, head: new Tag("head"), getElementById: id => TAGS[id] || null,
  createElement: name => new Tag(name), addEventListener: (name, act) => told_all.addEventListener(name, act),
  dispatchEvent: event => told_all.fire(event.type) };
globalThis.Event = class { constructor(type) { this.type = type; } };
globalThis.getComputedStyle = () => ({ getPropertyValue: () => root.dataset.theme === "dark" ? " #eeeeee" : " #111111" });
globalThis.addEventListener = (name, act) => page.addEventListener(name, act);
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.requestAnimationFrame = act => act();
const TIMERS = new Map();              // what waits for its time; ring() lets it come
let timers = 0;
globalThis.setTimeout = act => { timers += 1; TIMERS.set(timers, act); return timers; };
globalThis.clearTimeout = id => TIMERS.delete(id);
globalThis.location = { hash: HASH };
const save = how => (state, title, address) => { location.hash = address; SAVED.push([how, address]); };
globalThis.history = { pushState: save("push"), replaceState: save("replace") };
function load(tag) {                    // what a browser does with a new script tag: later, and well or badly
  LOADED.push(tag.src);
  const key = tag.src.split("/")[1].split(".")[0], file = FILES[key];
  Promise.resolve().then(() => { if (!file) return tag.onerror();
    if (key === "as_if") { window.AS_IF = file; return tag.onload(); }
    (window.RESORTS = window.RESORTS || {})[key] = JSON.parse(JSON.stringify(file)); tag.onload(); });
}
const ONE = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
globalThis.Plotly = { react(box, data, layout, config) {
  if (box === TAGS.profile) { PROFILES.push(JSON.parse(JSON.stringify({ data, layout }))); return Promise.resolve(box); }
  DRAWN.push({ data, layout: JSON.parse(JSON.stringify(layout)), config });
  box.data = data; box.layout = layout;
  const ranges = ["x", "y", "z"].map(axis => layout.scene[axis + "axis"].range), size = ranges.map(([low, high]) => high - low);
  const flat = [2/size[0],0,0,0, 0,2/size[1],0,0, 0,0,0,0, -1,-1,0,1];      // from straight above, the ground fills the picture
  box._fullLayout = { scene: { _scene: { getCamera: () => box.layout.scene.camera, dataScale: [1, 1, 1],
    glplot: { cameraParams: { projection: ONE, view: ONE, model: flat } } } } };
  return Promise.resolve(box); } };
"""         # what the scripts of the page use of a browser and of plotly; needs the names that visit() sets before it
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
const press = async (key, more = {}) => { page.fire("keydown", { key, target: root, ...more }); await wait(); };
const ring = async () => { const acts = [...TIMERS.values()]; TIMERS.clear(); for (const act of acts) act(); await wait(); };
const come = async hash => { location.hash = hash; page.fire("popstate"); page.fire("hashchange"); await wait(); };
(async () => { const told = []; const tell = extra => told.push({ ...now(), ...extra }); await wait();
%s
  print(JSON.stringify(told)); })();
"""         # one visit to the page; tell() notes what it looks like


def entry(key, label, runs, dev):
    return {"key": key, "label": label, "name": label, "region": "UT", "named": True, "lat": 40, "lon": -111, "step": 25,
            "n": len(runs.split()), "nearby": 0, "areas": 0, "dev": dev, "test": 0, "same": {"dev": [0] * 3, "test": [0] * 3},
            "others": [], "runs": runs, "group": f"g-{key}", "comparable": True}


INDEX = {"built": "2026-12-24T10:00:00+00:00", "snapshot": "2026-11-08T21:21:00Z", "quick": False, "opened": True, "part": False,
         "credits": ["Map data: OpenStreetMap contributors (ODbL)", "U.S. Geological Survey"],
         "classes": ["easy", "intermediate", "advanced", "expert"],
         "models": [{"name": f"candidate_{i}", "title": f"Candidate {i} (F{i})", "recommended": i == 2, "movable": True}
                    for i in (1, 2, 3)],
         "kinds": {kind: {"evidence": evidence, "badge": badge, "text": text}
                   for kind, (evidence, badge, text) in rs.KINDS.items()},
         "warnings": rs.WARNINGS, "drops": {"R05": "not in use"},
         **{name: [{"column": column, "label": label, "unit": unit, "digits": digits}
                   for column, (label, unit, digits) in own.items()]
            for name, own in (("figures", rs.FIGURES), ("group_figures", rs.GROUP_FIGURES))},
         "ranges": {"line": {"p90_grade_pct": [[10, 29], [18, 44], [29, 65], [39, 90]]},
                    "area": {"p90_grade_pct": [[5, 15], [20, 50], [30, 70], [40, 80]]}},
         "trust": {"line": [[{"from": 0.25, "to": 0.6, "n": 5, "same": 2}, {"from": 0.6, "to": 1, "n": 3410, "same": 2114}]] * 3,
                   "area": [[{"from": 0.25, "to": 1, "n": 8, "same": 4}]] * 3},
         "resorts": [entry("w8", "Beta, CO", "w8", 1), entry("w9", "Broken, CO", "w9 w10", 0),
                     entry("w1", "Alpha, UT", "w1 w2 w3 w4 w5 w6 w7", 2)]}


def made_up_resort(key, runs, areas=()):
    """A resort file on ground that rises 1 m in 5 to the north, 400 m wide and 300 m long, in the units of the files.

    runs: (id, name, kind, rating, classes of the candidates, tens of metres from the west edge). areas: the first five.
    """
    ground = [[50 * j for _ in range(17)] for j in range(13)]
    values = {"p90_grade_pct": 20, "slope_p90_grp_rank": 0.5, "grp_n_runs": 20, "length_m": 280, "ele_max": 2070,
              "grooming_cat": "untagged", "dem_source": "usgs-1m", "dem_res_m": 1}
    figures = [values.get(column) for column in rs.FIGURES]

    def facts(k, n, kind, y, c):
        return {"k": k, "n": n, "at": [40, -111], "kind": kind, "y": y, "raw": None if y is None else INDEX["classes"][y], "c": c,
                "p": c and [[700 if level == given else 100 for level in range(4)] for given in c], "f": figures, "w": [],
                "seen": True, "drop": "R05" if kind == "dropped" else None, "also": None, "m": None, "wi": None}

    return {"key": key, "epsg": 32612, "x0": 0, "y0": 0, "base": 2000, "terrain": {"step": 25, "z": ground},
            "runs": [facts(*own) | {"l": [[10 * x, 2900, 580, 10 * x, 100, 20]]} for *own, x in runs],
            "areas": [facts(*own) | {"l": [[3500, 100, 20, 3800, 100, 20, 3800, 900, 180, 3500, 100, 20]],
                                     "path": [[3780, 850, 170, 3700, 100, 20]]} for own in areas],
            "lifts": [{"k": "w90", "n": None, "t": "chair_lift", "l": [200, 100, 20, 200, 2900, 580]}]}


FILES = {
    "w1": made_up_resort("w1", [("w1", "Mine", "dev", 1, [1, 2, 1], 50), ("w2", "Shaft", "dev", 3, [1, 1, 3], 100),
                                ("w3", "Mine", "test_out", 0, [0, 0, 0], 150), ("w4", None, "held_back", None, None, 200),
                                ("w5", "Gone", "dropped", 2, None, 250), ("w6", "Glade", "unrated", None, [2, 3, 3], 300)],
                         [("w7", "Bowl", "dev", 3, [3, 2, 3])]),
    "w8": made_up_resort("w8", [("w8", "Far Out", "dev", 1, [1, 1, 1], 200)])}


def visit(tmp_path, story, start="", index=INDEX, files=FILES):
    """Open the page at an address in the stand-in browser and do what the story says; what tell() noted, and the rest."""
    html = html_of()
    setup = {"IDS": re.findall(r'<(\w+)\b[^>]*?\bid="([^"]+)"', html), "HIDDEN": re.findall(r'\bid="([^"]+)"[^>]* hidden>', html),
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
    assert seen["ground"] == ("Ground drawn every 25 m; shorter steep pitches are smoothed. The height profile of a chosen run "
                              "shows where it is steep.")
    assert all(credit in seen["foot"] for credit in INDEX["credits"]) and "2026-11-08" in seen["foot"]
    words = " | ".join(seen["legend"])
    for text in ("Rated harder by one 1 development", "Rated easier by two or more 1 development", "Same rating 1 test",
                 "Nothing to compare 3 without a comparison", "Lifts 1", "Rated easier by one 1 development (areas)",
                 "Outlines: runs mapped only as areas, in the colours above 1"):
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
    resort = made_up_resort("w1", [("w1", "Mine", "dev", 1, [1, 2, 1], 50)])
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
    assert "\u25c6 advanced 1 development, 1 development (areas)" in seen[3]["legend"]
    assert "\u25cf easy no runs" in seen[3]["legend"]            # w3 is out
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
def test_return_in_the_run_field_takes_the_first_row(tmp_path):
    """Unless the arrow keys marked another one, or the text finds nothing."""
    seen = visit(tmp_path, """
        const look = () => tell({ rows: TAGS["run-list"].children.map(tag => tag.text), hidden: TAGS["run-list"].hidden });
        const write = text => { TAGS.run.focus(); TAGS.run.value = text; TAGS.run.fire("input"); };
        const key = async key => { TAGS.run.fire("keydown", { key }); await wait(); };
        write("mine"); look(); await key("Enter"); look(); write("mine"); await key("ArrowUp"); await key("Enter"); look();
        write("nowhere"); await key("Enter"); look();
        TAGS.run.blur(); await press("Escape"); TAGS.run.focus(); await key("Enter"); look();""")
    typed, first, last, nothing, empty = seen
    assert typed["rows"] == ["Mine, 280 m, top 2,070 m, easy [w3]", "Mine, 280 m, top 2,070 m, intermediate [w1]"]
    assert typed["hash"] == "#resort=w1&model=2"                # typing alone chooses nothing
    assert first["hash"] == "#resort=w1&run=w3&model=2" and first["run"] == typed["rows"][0] and first["hidden"] is True
    assert last["hash"] == "#resort=w1&run=w1&model=2" and last["run"] == typed["rows"][1]
    assert nothing["hash"] == last["hash"] and nothing["rows"] == ["Nothing matches"] and nothing["hidden"] is False
    assert empty["hash"] == "#resort=w1&model=2" and len(empty["rows"]) == 7 and empty["hidden"] is False


@needs_jsc
def test_return_in_the_resort_field_takes_the_first_row(tmp_path):
    """Unless the arrow keys marked another one. Without a match, or without a letter or a digit, nothing changes."""
    seen = visit(tmp_path, """
        const list = TAGS["resort-list"], look = () => tell({ rows: list.children.map(tag => tag.text), hidden: list.hidden,
          loaded: LOADED.length, saved: SAVED.length });
        const write = text => { TAGS.resort.focus(); TAGS.resort.value = text; TAGS.resort.fire("input"); };
        const key = async key => { TAGS.resort.fire("keydown", { key }); await wait(); };
        look(); for (const text of ["", "--", "nowhere"]) { write(text); await key("Enter"); look(); }
        write("o"); look(); await key("Enter"); look(); TAGS.resort.blur();
        write("o"); await key("ArrowUp"); await key("Enter"); look();""", "#run=w2")
    before, empty, wordless, nothing, typed, first, last = seen
    for unchanged in (empty, wordless, nothing):
        assert unchanged["hash"] == before["hash"] == "#resort=w1&run=w2&model=2" and unchanged["hidden"] is False
        assert (unchanged["loaded"], unchanged["saved"], unchanged["run"]) == (1, before["saved"], "Shaft, expert [w2]")
    assert len(empty["rows"]) == len(wordless["rows"]) == 3 and nothing["rows"] == ["Nothing matches"]
    assert typed["rows"] == ["Beta, CO", "Broken, CO"] and typed["hash"] == before["hash"]          # typing alone chooses nothing
    assert first["resort"] == "Beta, CO" and first["hash"] == "#resort=w8&model=2" and first["hidden"] is True
    assert "resorts/w9.js" in last["message"] and last["resort"] == "Beta, CO"      # the marked row: its file does not exist


@needs_jsc
def test_emptying_the_run_field_clears_the_choice(tmp_path):
    """At once, and the list stays open for the next search. An empty Resort field changes nothing: there is always a resort."""
    seen = visit(tmp_path, """
        const write = async (id, text) => { TAGS[id].focus(); TAGS[id].value = text; TAGS[id].fire("input"); await wait(); };
        const look = () => tell({ rows: TAGS["run-list"].children.length, hidden: TAGS["run-list"].hidden, drawn: DRAWN.length,
          panel: TAGS["panel-run"].text, focus: document.activeElement.name, saved: SAVED[SAVED.length - 1][0] });
        await write("run", "shaf"); look(); await write("run", ""); look(); await write("run", " "); look();
        TAGS.run.fire("keydown", { key: "Escape" }); look(); await type("run", "shaft"); await write("resort", ""); look();
        TAGS.resort.blur(); look();""", "#run=w2")
    typed, emptied, still, left, resort, back = seen
    assert typed["hash"] == "#resort=w1&run=w2&model=2" and typed["panel"].startswith("Shaft")
    assert emptied["hash"] == "#resort=w1&model=2" and emptied["panel"].startswith("No run is chosen")
    assert emptied["saved"] == "push" and emptied["camera"] == typed["camera"]          # Back brings the run back; the view stays
    assert (emptied["rows"], emptied["hidden"], emptied["focus"]) == (7, False, "run")
    assert still["drawn"] == emptied["drawn"] == typed["drawn"] + 1                     # once
    assert left["hash"] == emptied["hash"] and left["run"] == "" and left["hidden"] is True
    assert resort["hash"] == "#resort=w1&run=w2&model=2" == back["hash"] and back["resort"] == "Alpha, UT"


@needs_jsc
def test_what_goes_wrong_is_said_and_the_view_stays(tmp_path):
    seen = visit(tmp_path, """
        tell(); await type("resort", "broken"); tell(); await type("run", "xyz"); tell();""", "#run=w77&resort=nonsense")
    assert "w77" in seen[0]["message"] and "No resort holds" in seen[0]["message"] and seen[0]["hash"] == "#resort=w1&model=2"
    assert "resorts/w9.js" in seen[1]["message"] and seen[1]["resort"] == "Alpha, UT" and seen[1]["hash"] == seen[0]["hash"]
    assert seen[1]["names"] == seen[0]["names"]
    assert seen[2]["hash"] == seen[0]["hash"]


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
def test_a_click_selects_and_a_click_on_the_ground_changes_nothing(tmp_path):
    """The picture is 800 pixels wide for 400 m of ground: the run 100 m from the west edge is at 200 pixels."""
    seen = visit(tmp_path, """
        tell(); await click(203, 300); tell({ drawn: DRAWN.length }); TAGS.plot.fire("mousemove", { clientX: 301, clientY: 300 });
        tell({ tip: TAGS.tip.text, hidden: TAGS.tip.hidden }); await click(550, 300);
        tell({ drawn: DRAWN.length, panel: TAGS["panel-run"].text });
        TAGS.plot.fire("mousemove", { clientX: 550, clientY: 300 }); tell({ hidden: TAGS.tip.hidden });
        TAGS.plot.fire("mousedown", { clientX: 301, clientY: 300 }); page.fire("mouseup", { clientX: 301, clientY: 306 });
        await wait(); tell(); await click(703, 550); tell(); await click(550, 300); tell(); await press("Escape"); tell();""")
    assert seen[1]["hash"] == "#resort=w1&run=w2&model=2" and seen[1]["run"] == "Shaft, expert [w2]"
    before, after = (view["camera"] for view in seen[:2])
    assert after["center"] != before["center"] and seen[1]["revision"] != seen[0]["revision"]
    for axis in "xyz":                                                          # the view shifts; it neither turns nor zooms
        assert after["eye"][axis] - after["center"][axis] == pytest.approx(before["eye"][axis] - before["center"][axis])
    assert "Mine" in seen[2]["tip"] and "Official rating: easy" in seen[2]["tip"] and seen[2]["hidden"] is False
    assert "Candidate 2 (F2): easy" in seen[2]["tip"]
    assert seen[3]["hash"] == seen[1]["hash"] and seen[3]["run"] == "Shaft, expert [w2]" and seen[3]["camera"] == after
    assert seen[3]["panel"].startswith("Shaft") and seen[3]["drawn"] == seen[1]["drawn"]
    assert seen[4]["hidden"] is True
    assert seen[5]["hash"] == seen[3]["hash"]                   # the button came up elsewhere: the view was turned
    assert seen[6]["run"] == seen[7]["run"] == "Bowl, area, expert [w7]"
    assert seen[8]["hash"] == "#resort=w1&model=2" and seen[8]["run"] == ""             # Esc is what clears the choice


@needs_jsc
def test_the_wheel_zooms_only_after_a_click_into_the_view(tmp_path):
    """Before that it scrolls the page. The page stops a wheel event on its way down to plotly, which would zoom."""
    seen = visit(tmp_path, """
        const wheel = () => { let stopped = false, prevented = false; TAGS.plot.fire("wheel", { deltaY: 100,
          stopPropagation() { stopped = true; }, preventDefault() { prevented = true; } }); tell({ stopped, prevented }); };
        const release = (x, y, target) => page.fire("mouseup", { clientX: x, clientY: y, target });
        wheel(); await click(550, 300); wheel(); TAGS.plot.fire("mousemove", { clientX: 550, clientY: 310 }); wheel();
        TAGS.plot.fire("mouseleave"); wheel();
        TAGS.plot.fire("mousedown", { clientX: 550, clientY: 300 }); release(600, 300, TAGS.plot); wheel();
        TAGS.plot.contains = tag => tag === TAGS.plot;
        TAGS.plot.fire("mousedown", { clientX: 550, clientY: 1 }); TAGS.plot.fire("mouseleave"); release(550, -1, root); wheel();
        TAGS.plot.fire("mousedown", { clientX: 550, clientY: 300 }); release(550, 300, TAGS.plot); await wait(); wheel();
        tell({ how: TAGS.plot.how.wheel });""")
    assert [view["stopped"] for view in seen[:4]] == [True, False, False, True]         # a click; until the pointer leaves
    assert [view["stopped"] for view in seen[4:7]] == [True, True, False]       # turning it, or letting go beside it, is none
    assert not any(view["prevented"] for view in seen[:7])                      # or the page would not scroll
    assert seen[7]["how"]["capture"] is True                                    # before plotly, whose canvas lies deeper


@needs_jsc
def test_the_click_that_gives_the_view_the_wheel_keeps_the_chosen_run(tmp_path):
    """Choose a run by name, click beside it, zoom: what the note under the view says to do."""
    [chosen, zoomed] = visit(tmp_path, """
        await type("run", "shaft"); tell(); await click(550, 300); let stopped = false;
        TAGS.plot.fire("wheel", { deltaY: 100, stopPropagation() { stopped = true; } });
        tell({ stopped, panel: TAGS["panel-run"].text });""")
    assert zoomed["stopped"] is False and zoomed["panel"].startswith("Shaft")
    assert zoomed["hash"] == chosen["hash"] == "#resort=w1&run=w2&model=2" and zoomed["camera"] == chosen["camera"]


@needs_jsc
def test_the_view_has_the_focus_after_a_run_is_chosen_by_name(tmp_path):
    """So that n, p and Esc work at once. The field keeps its text, and typing into it again works as before."""
    seen = visit(tmp_path, """
        const box = TAGS.run, list = TAGS["run-list"];
        const look = () => tell({ focus: document.activeElement.name, list: list.hidden });
        const write = async text => { box.focus(); box.fire("click"); box.value = text; box.fire("input"); };
        await write("shaft"); look(); box.fire("keydown", { key: "Enter" }); await wait(); look();
        await press("n", { target: document.activeElement }); look(); await write("mine"); look();
        list.children[0].fire("click"); await wait(); look(); await press("Escape", { target: document.activeElement }); look();
        await write("xyz"); box.fire("keydown", { key: "Enter" }); await wait(); look();
        TAGS.resort.focus(); TAGS.resort.value = "beta"; TAGS.resort.fire("input");
        TAGS.resort.fire("keydown", { key: "Enter" }); await wait(); look();""")
    typed, entered, stepped, again, clicked, cleared, nothing, resort = seen
    assert (typed["focus"], typed["list"], typed["run"]) == ("run", False, "shaft")
    assert (entered["focus"], entered["list"], entered["run"]) == ("plot", True, "Shaft, expert [w2]")
    assert stepped["hash"] == "#resort=w1&run=w1&model=2" and stepped["focus"] == "plot"        # the key was not typed anywhere
    assert (again["focus"], again["list"], again["run"]) == ("run", False, "mine")
    assert (clicked["focus"], clicked["run"]) == ("plot", "Mine, 280 m, top 2,070 m, easy [w3]")
    assert cleared["hash"] == "#resort=w1&model=2" and cleared["run"] == ""
    assert nothing["focus"] == "run" and nothing["list"] is False                               # no run was chosen
    assert resort["resort"] == "Beta, CO" and resort["focus"] == "resort"                       # only the Run field gives it away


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


@needs_jsc
def test_after_a_far_zoom_the_next_run_is_seen_from_above(tmp_path):
    """However the next run is chosen, by a key or by a click, and also when only the heights change."""
    seen = visit(tmp_path, """
        const zoom = () => { const { center } = TAGS.plot.layout.scene.camera;
          TAGS.plot.layout.scene.camera = { center, eye: { ...center, z: center.z - .008 }, up: { x: 0, y: 0, z: 1 } }; };
        tell(); await type("run", "shaft"); zoom(); await press("n"); tell(); zoom(); await click(301, 300); tell();
        zoom(); await set("exaggeration", { value: "2" }); tell();""")
    sides = []
    for view in seen:
        by = np.array([view["camera"]["eye"][axis] - view["camera"]["center"][axis] for axis in "xyz"])
        sides.append((by / np.linalg.norm(by)).tolist())
    assert [view["run"][:4] for view in seen] == ["", "Mine", "Mine", "Mine"] and seen[1]["hash"] != seen[2]["hash"]
    assert all(side == pytest.approx(sides[0]) for side in sides[1:]) and sides[0][2] > 0.5


# ---------------------------------------------------------------- the page: panel, profile, shares and disagreements

def changed(runs, **more):
    """FILES, in which runs of the resort w1 (key -> fields) say something else, and more tops fields of the file."""
    resort = FILES["w1"] | {"runs": [run | runs.get(run["k"], {}) for run in FILES["w1"]["runs"]]} | more
    return FILES | {"w1": resort}


def with_entry(**fields):
    """INDEX, in which the entry of the resort w1 has other fields."""
    return INDEX | {"resorts": [own | fields if own["key"] == "w1" else own for own in INDEX["resorts"]]}


@needs_jsc
def test_the_panel_says_all_about_a_run(tmp_path):
    files = changed({"w1": {"m": ["w1", "w50"], "w": ["mixed_rating"], "also": "easy;intermediate"}})
    [seen] = visit(tmp_path, """
        const panel = TAGS["panel-run"], links = panel.all("links")[0].children;
        tell({ parts: panel.children.map(tag => tag.text), links: links.map(tag => [tag.text, tag.href]),
          odds: panel.all("odds").map(bar => bar.children.map(part => [part.style.flexGrow, part.className])),
          strips: panel.all("strip").map(tag => tag.title), warnings: TAGS["panel-warnings"].text });""", "#run=w1", files=files)
    said = seen["parts"]
    assert said[0] == "Mine" and seen["links"][:2] == [["OpenStreetMap", "https://www.openstreetmap.org/way/1"],
                                                      ["history", "https://www.openstreetmap.org/way/1/history"]]
    assert seen["links"][-1] == ["w50", "https://www.openstreetmap.org/way/50"] and "joined from" in said[1]
    assert said[2].startswith("Used in training The finished model was trained on this run")
    assert said[3] == "Official: Intermediate. Model: Advanced, one class harder. The model gave Intermediate 10%."
    assert "Candidate 1 (F1): Intermediate easy 10% intermediate 70%" in said[4] and "Outlined: the official rating" in said[4]
    assert seen["odds"][1] == [["100", ""], ["100", "official"], ["700", ""], ["100", ""]] and len(seen["odds"]) == 3
    assert said[5] == "The models disagree with each other: two say Intermediate, one says Advanced."
    assert said[6].endswith("matched the official rating in 62% of 3,410 runs mapped as lines.") and said[7] == "What this run looks like"
    assert "steeper than 45% of the 20 runs and run areas in and around this resort" in said[8] and "Length 280 m" in said[8]
    assert "Steepest tenth, along the run 20% grade (11°)" in said[8]
    assert seen["strips"] == ["easy: 10% grade (6°) to 29% grade (16°); intermediate: 18% grade (10°) to 44% grade (24°); "
                              "advanced: 29% grade (16°) to 65% grade (33°); expert: 39% grade (21°) to 90% grade (42°)"]
    assert seen["warnings"].endswith("the hardest is used. Ratings of the pieces: easy, intermediate.")


@needs_jsc
def test_the_panel_of_the_other_kinds_of_runs(tmp_path):
    """A run held back for the final test shows neither its rating nor a prediction."""
    seen = visit(tmp_path, """
        const look = () => tell({ parts: TAGS["panel-run"].children.map(tag => tag.text), text: TAGS.panel.text,
          lit: TAGS["panel-run"].all("lit").length, profile: !TAGS["profile-part"].hidden,
          warnings: TAGS["panel-warnings"].text });
        look(); for (const run of ["w4", "w5", "w6"]) { await come("#run=" + run); look(); }""", files=changed(
            {"w4": {"w": ["coarse"]}}))
    nothing, held, dropped, unrated = seen
    assert "Click a run" in nothing["parts"][1] and nothing["profile"] is False
    assert held["parts"][0] == "Unnamed run" and held["parts"][2].startswith("Held back for the final test This run is kept")
    assert held["parts"][3] == "What this run looks like" and held["lit"] == 0 and held["profile"] is True
    words = " ".join(held["parts"])
    assert not any(word in words for word in ("Official", "Candidate", "cannot be checked", "The model gave", "matched the"))
    assert "10 m or 30 m" in held["warnings"]
    assert dropped["parts"][2] == "Left out Left out of the modeling: not in use." and dropped["lit"] == 0
    assert dropped["parts"][3] == "Official: Advanced. No prediction."
    assert unrated["parts"][2].endswith("The model trained on other runs of this resort.") and unrated["lit"] == 1
    assert unrated["parts"][3] == "Official: none. Model: Expert." and "Outlined" not in unrated["parts"][4]
    assert unrated["parts"][6] == UNCHECKED


def with_area(**fields):
    """FILES, in which the area of the resort w1 says something else."""
    [area] = FILES["w1"]["areas"]
    return changed({}, areas=[area | fields])


@needs_jsc
def test_the_panel_of_a_run_area(tmp_path):
    """The same as for a line, with what its figures are about, and with ranges and shares of areas only."""
    look = """tell({ parts: TAGS["panel-run"].children.map(tag => tag.text),
        strips: TAGS["panel-run"].all("strip").map(tag => tag.title),
        profile: !TAGS["profile-part"].hidden, note: TAGS["profile-note"].text, bands: TAGS["profile-bands"].text,
        warnings: TAGS["panel-warnings"].text });"""
    [area] = visit(tmp_path, look, "#run=w7")
    said = area["parts"]
    assert said[0] == "Bowl" and said[2].startswith("Used in training The finished model was trained on this run")
    assert said[3].startswith("Mapped only as an area, so it is drawn as an outline.") and "steepest 100 m and what" in said[3]
    assert said[4] == "Official: Expert. Model: Advanced, one class easier. The model gave Expert 10%."
    assert said[7].startswith("At resorts a model had not learned from, ")
    assert said[7].endswith("in 50% of 8 runs mapped only as areas.")
    assert "Length of the way down 280 m" in said[9] and "of each class that are mapped only as areas" in " ".join(said)
    assert area["strips"][0].startswith("easy: 5% grade (3°) to 15% grade (9°)")
    assert area["profile"] and area["note"].startswith(
        "Of one way down the area, from its highest to its lowest part. Downhill to the right.")
    assert "10° to 20° 75 m 100%" in area["bands"]              # of the way down, 75 m to the south and 15 m down
    [stuck] = visit(tmp_path, look, "#run=w7", files=with_area(path=[], w=["path_straight", "path_wide"]))
    assert not stuck["profile"] and stuck["parts"][4] == said[4]
    assert "straight direction from its top" in stuck["parts"][3] and "one way down" not in " ".join(stuck["parts"])
    assert "Length of the straight line down" in stuck["parts"][9]
    assert rs.WARNINGS["path_straight"] in stuck["warnings"] and rs.WARNINGS["path_wide"] in stuck["warnings"]
    held = {"kind": "held_back", "y": None, "raw": None, "c": None, "p": None}
    [closed] = visit(tmp_path, look, "#run=w7", files=with_area(**held))
    words = " ".join(closed["parts"])
    assert "Held back for the final test" in words and not any(word in words for word in ("Official", "Candidate", "matched the"))


@needs_jsc
def test_areas_are_drawn_as_outlines_in_the_colours_of_the_lines(tmp_path):
    """All in one trace, whatever their colours. The chosen one shows its way down as well, and the filters hold for areas."""
    second = FILES["w1"]["areas"][0] | {"k": "w70", "n": "Face", "y": 0, "raw": "easy", "c": [0, 0, 0], "path": []}
    index = with_entry(runs="w1 w2 w3 w4 w5 w6 w7 w70", areas=2)
    seen = visit(tmp_path, """
        const look = () => { const { data } = DRAWN[DRAWN.length - 1], of = name => data.find(trace => trace.name === name);
          const areas = of("Runs mapped as areas"); tell({ colors: areas ? [...new Set(areas.line.color)] : null,
            sizes: areas && [areas.x.length, areas.line.color.length], legend: TAGS.legend.text }); };
        look(); await set("mode", { value: "official" }); look(); await set("only", { checked: true }); look();
        await set("only", { checked: false }); await set("official-class", { value: "1" }); look();""",
                 index=index, files=changed({}, areas=[*FILES["w1"]["areas"], second]))
    by_difference, official, disagreeing, intermediate = seen
    assert len(by_difference["colors"]) == 2 == len(official["colors"]) and by_difference["colors"] != official["colors"]
    assert set(official["colors"]) == {md.GROUND_CLASS_COLORS[0], md.GROUND_CLASS_COLORS[3]}
    assert all(view["sizes"][0] == view["sizes"][1] for view in (by_difference, official, disagreeing))
    assert disagreeing["colors"] == [md.GROUND_CLASS_COLORS[3]] and "in the colours above 1" in disagreeing["legend"]
    assert intermediate["colors"] is None and "Outlines" not in intermediate["legend"]          # none is intermediate
    assert "2 development (areas)" in intermediate["legend"]                                    # both are filtered out


@needs_jsc
def test_a_chosen_area_shows_its_way_down_in_its_own_colour(tmp_path):
    seen = visit(tmp_path, """
        const look = () => { const own = DRAWN[DRAWN.length - 1].data.find(trace => trace.name === "Chosen run");
          tell({ color: own.line.color, x: own.x }); };
        look(); await set("mode", { value: "official" }); look(); await type("run", "face"); look();""", "#run=w7",
                 files=changed({}, areas=[*FILES["w1"]["areas"], FILES["w1"]["areas"][0]
                                           | {"k": "w70", "n": "Face", "path": []}]),
                 index=with_entry(runs="w1 w2 w3 w4 w5 w6 w7 w70", areas=2))
    by_difference, official, without = seen
    assert official["color"] == md.GROUND_CLASS_COLORS[3] != by_difference["color"]
    assert 370 in official["x"] and 370 not in without["x"] and 350 in without["x"]     # the way down ends 370 m from the west


@needs_jsc
def test_where_a_line_and_an_outline_meet_a_click_means_the_line(tmp_path):
    along = [[1000, 2900, 580, 1000, 100, 20, 1200, 100, 20, 1200, 2900, 580, 1000, 2900, 580]]         # one side is the run w2
    seen = visit(tmp_path, "await click(200, 300); tell(); await click(240, 300); tell();", files=with_area(l=along))
    assert [view["run"][:5] for view in seen] == ["Shaft", "Bowl,"]


@needs_jsc
def test_the_shares_of_areas_are_counted_apart_from_those_of_lines(tmp_path):
    seen = visit(tmp_path, """
        const look = () => tell({ tiles: TAGS.tiles.children.map(tag => tag.text), title: TAGS["tiles-title"].text,
          list: TAGS.list.children.map(tag => tag.children[0].text), box: TAGS.evidence.value });
        look(); await set("evidence", { value: "dev_area" }); look(); await press("n"); look();""")
    lines, areas, chosen = seen
    assert lines["box"] == "dev" and lines["list"] == ["Shaft", "Mine"] and lines["tiles"][0] == "Same rating 0 of 2 runs"
    assert areas["list"] == ["Bowl"] and areas["tiles"][:3] == ["Same rating 0 of 1 run", "Rated harder 0 of 1 run",
                                                                "Rated easier 1 of 1 run"]
    assert areas["title"].endswith("counted here: development runs mapped only as areas.")
    assert chosen["hash"] == "#resort=w1&run=w7&model=2" and chosen["box"] == "dev_area"
    [only] = visit(tmp_path, "tell({ box: TAGS.evidence.value });", files=changed(
        {key: {"kind": "unrated", "y": None, "raw": None} for key in ("w1", "w2", "w3")}))
    assert only["box"] == "dev_area"                            # the first kind of evidence that this resort has


@needs_jsc
def test_development_and_test_runs_are_never_added_up(tmp_path):
    files = changed({"w3": {"c": [0, 2, 0], "p": [[100, 200, 600, 100]] * 3}})
    seen = visit(tmp_path, """
        const look = () => tell({ tiles: TAGS.tiles.children.map(tag => tag.text), title: TAGS["tiles-title"].text,
          list: TAGS.list.children.map(tag => tag.text), cross: TAGS.cross.children.map(tag => tag.children.map(own => own.text)),
          judgement: TAGS.judgement.text, box: TAGS.evidence.value, note: TAGS["list-note"].text,
          options: TAGS.evidence.children.map(tag => [tag.text, tag.disabled]) });
        look(); await set("evidence", { value: "test" }); look(); await set("model", { value: "1" }); look();
        await type("resort", "beta"); look(); await type("resort", "alpha"); look();""", files=files)
    dev, test, other, beta, again = seen
    assert dev["tiles"] == ["Same rating 0 of 2 runs", "Rated harder 1 of 2 runs", "Rated easier 1 of 2 runs",
                            "Within 1 1 of 2 runs", "Within 2 2 of 2 runs", "Average difference \u22120.50 classes"]
    assert dev["title"] == "Candidate 2 (F2) at Alpha, UT, counted here: development runs mapped as lines."
    assert "too few runs" in dev["judgement"] and dev["box"] == "dev" and dev["options"] == [
        ["Development runs mapped as lines: 2", False], ["Test runs mapped as lines: 1", False],
        ["Development runs mapped only as areas: 1", False], ["Test runs mapped only as areas: 0", True]]
    assert dev["cross"] == [["Official rating", *(f"Model: {name}" for name in INDEX["classes"])], ["easy", *"0000"],
                            ["intermediate", *"0010"], ["advanced", *"0000"], ["expert", *"0100"]]
    assert dev["list"] == ["Shaft expert intermediate two classes easier 10% 20% grade (11°)",
                           "Mine intermediate advanced one class harder 10% 20% grade (11°)"]
    assert dev["note"].startswith("2 runs.")
    assert test["tiles"][:2] == ["Same rating 0 of 1 run", "Rated harder 1 of 1 run"]
    assert "here: test runs mapped as lines." in test["title"]
    assert test["list"] == ["Mine easy advanced two classes harder 10% 20% grade (11°)"]
    assert test["cross"][1] == ["easy", *"0010"]
    assert other["box"] == "test" and other["tiles"][0] == "Same rating 1 of 1 run"     # the choice outlasts another model
    assert other["list"] == [] and other["note"] == "There is none."
    assert beta["options"][1] == ["Test runs mapped as lines: 0", True]
    assert beta["box"] == "dev" == again["box"]                 # but not another resort


@needs_jsc
def test_a_resort_with_test_runs_only(tmp_path):
    files = changed({key: {"kind": "test_out"} for key in ("w1", "w2")})
    seen = visit(tmp_path, """
        const look = () => tell({ box: TAGS.evidence.value, tiles: TAGS.tiles.children.length, list: TAGS.list.children.length,
          note: TAGS.note.children.map(tag => [tag.className, tag.text]) });
        look();""", files=files)
    assert seen[0]["box"] == "test" and seen[0]["tiles"] == 6 and seen[0]["list"] == 2
    kind, text = seen[0]["note"][0]
    assert kind == "banner" and text.startswith("3 runs here belong to the final test. Look, but do not tune the model")
    [none] = visit(tmp_path, """tell({ tiles: TAGS.tiles.children.length, text: TAGS.judgement.text });""",
                   files=changed({key: {"kind": "held_back", "y": None, "raw": None, "c": None, "p": None}
                                  for key in ("w1", "w2", "w3")}, areas=[]))
    assert none["tiles"] == 0 and "nothing to compare" in none["text"]


@needs_jsc
def test_one_way_differences_of_a_large_resort(tmp_path):
    many = [(f"w{i}", f"Run {i}", "dev", 1, [1, 2 if i <= 10 else 1, 1], 10 * i) for i in range(1, 31)]
    index = with_entry(runs=" ".join(run[0] for run in many), others=["Brighton, UT"], named=False, label="Near Alpha, UT")
    [seen] = visit(tmp_path, """tell({ tiles: TAGS.tiles.children.map(tag => tag.text), text: TAGS.judgement.text,
        notes: TAGS.note.text });""", "#resort=w1", index, {"w1": made_up_resort("w1", many)})
    assert seen["tiles"][:2] == ["Same rating 67% (20 of 30 runs)", "Rated harder 33% (10 of 30 runs)"]
    assert seen["text"] == "Most differences here go one way. The resort may simply rate softer than others."
    assert "together: this resort; Brighton, UT." in seen["notes"] and "called after a mapped place" in seen["notes"]


@needs_jsc
def test_the_list_selects_and_sorts(tmp_path):
    seen = visit(tmp_path, """
        const rows = () => TAGS.list.children, heads = TAGS["list-head"].children;
        const look = () => tell({ list: rows().map(tag => tag.children[0].text), saved: SAVED.length,
          current: rows().map(tag => tag.attributes["aria-current"]), sorts: heads.map(tag => tag.attributes["aria-sort"]),
          focus: rows().every(tag => tag.tabIndex === 0), heads: heads.map(tag => tag.text) });
        look(); const first = rows()[0]; first.fire("click"); await wait(); look(); tell({ same: first === rows()[0] });
        rows()[1].fire("keydown", { key: "Tab" }); rows()[1].fire("keydown", { key: "Enter" }); await wait(); look();
        for (let i = 0; i < 3; i++) { heads[0].children[0].fire("click"); look(); }
        heads[5].children[0].fire("click"); look();""")
    opened, clicked, same, entered, up, down, none, steepest = seen
    assert opened["list"] == ["Shaft", "Mine"] and opened["focus"] and opened["sorts"] == ["none"] * 6
    assert clicked["hash"] == "#resort=w1&run=w2&model=2" and clicked["saved"] == opened["saved"] + 1
    assert clicked["current"] == ["true", "false"] and clicked["camera"] != opened["camera"]
    assert same["same"] is True                                 # the rows are not made anew, so the focus stays on them
    assert entered["hash"] == "#resort=w1&run=w1&model=2"
    assert up["list"] == ["Mine", "Shaft"] and up["sorts"][0] == "ascending" and up["current"] == ["true", "false"]
    assert down["list"] == ["Shaft", "Mine"] and down["sorts"][0] == "descending" and none["sorts"] == ["none"] * 6
    assert steepest["sorts"][5] == "descending" and steepest["heads"][5] == "Steepest tenth (grade)"


@needs_jsc
def test_the_keys_step_through_the_list(tmp_path):
    seen = visit(tmp_path, """
        const look = () => tell({ saved: SAVED.map(([how]) => how) });
        await press("Escape"); await press("p"); look(); await press("n"); look(); await press("n"); look();
        await press("p"); look(); await press("n", { target: TAGS.run }); await press("Escape", { target: TAGS.run });
        await press("n", { metaKey: true }); look();
        TAGS.only.type = "checkbox"; await press("n", { target: TAGS.only }); look();
        await press("p", { target: TAGS.mode }); look(); await press("Escape"); look();
        type("resort", "beta"); page.fire("keydown", { key: "n", target: root }); await wait(); look();
        await press("n"); look();""")
    runs = [view["hash"].split("run=")[1].split("&")[0] if "run=" in view["hash"] else None for view in seen]
    assert runs[:5] == ["w1", "w1", "w1", "w2", "w2"]           # from the end, where it stops; a text field keeps its letters
    assert runs[5:] == ["w1", "w2", None, None, None]           # but a tick box and a menu do not; Beta has nothing to step to
    assert [view["saved"].count("push") for view in seen] == [0] * 7 + [1, 2, 2]        # Back passes over the steps
    assert seen[8]["resort"] == "Beta, CO"                      # a key pressed while a file loads does not hold it up


@needs_jsc
def test_the_profile_is_drawn_in_the_colours_of_the_theme(tmp_path):
    run = {"l": [[0, 0, 0, 0, 1000, 500], [1000, 0, 0, 1000, 1000, 100, 1000, 2000, 50]]}       # 100 m up, another 100, and down
    seen = visit(tmp_path, """
        const look = () => tell({ note: TAGS["profile-note"].text, table: TAGS["profile-bands"].children.map(tag => tag.text),
          last: PROFILES[PROFILES.length - 1], drawn: [PROFILES.length, DRAWN.length] });
        look(); told_all.fire("DOMContentLoaded"); TAGS.theme.onclick(); await wait(); look();""", "#run=w1",
                 files=changed({"w1": run}))
    light, dark = seen
    assert light["note"] == (
        "Downhill to the right. Heights are drawn 2.5 times as large as distances. The 3D view smooths short steep pitches; the "
        "profile shows where the run is steep. The table below is measured on the simplified line of this picture. The shares in "
        "the table above are measured on every height sample and are what the models use; the two can differ by several points.")
    assert light["table"][0] == "Steepness of the line as drawn Length Share" and "40\u00b0 or more 0 m 0%" in light["table"]
    assert light["table"][-1] == "Climbs 200 m 67%" and "10\u00b0 to 20\u00b0 0 m 0%" in light["table"]
    figure = go.Figure(data=light["last"]["data"], layout=light["last"]["layout"])      # plotly refuses a setting it doesn't know
    assert figure.layout.yaxis.scaleratio == 2.5 and figure.layout.yaxis.scaleanchor == "x"
    assert figure.layout.yaxis.constrain == figure.layout.xaxis.constrain == "domain"
    assert dark["drawn"] == [light["drawn"][0] + 1, light["drawn"][1]]          # the 3D view has the same colours in both
    fills = [[trace["fillcolor"] for trace in view["last"]["data"][:-1]] for view in seen]
    assert fills == [["#8f8c86", md.BAND_COLORS[theme][0]] for theme in ("light", "dark")]
    assert [trace.fillpattern.shape for trace in figure.data[:-1]] == ["/", None]       # climbs are grey, and striped
    assert light["last"]["data"][-1]["line"]["color"] == "#111111" and dark["last"]["data"][-1]["line"]["color"] == "#eeeeee"


@needs_jsc
def test_a_run_in_one_band_lies_wholly_in_it(tmp_path):
    """The lengths of its stretches add up to 999.9999999999999 thousandths of the run."""
    run = {"l": [[500, 2900, 900, 500, 2368, 634, 500, 1748, 324, 500, 1252, 76]]}
    [seen] = visit(tmp_path, """tell({ table: TAGS["profile-bands"].children.map(tag => tag.text) });""", "#run=w1",
                   files=changed({"w1": run}))
    assert seen["table"][3] == "20° to 30° 165 m 100%"
    assert all(row.endswith(" 0 m 0%") for i, row in enumerate(seen["table"]) if i not in (0, 3))


@needs_jsc
def test_the_profile_is_drawn_again_when_the_window_has_a_new_size(tmp_path):
    """Once, when the size has been still for a moment, and as wide as its place is then."""
    seen = visit(tmp_path, """
        const look = () => tell({ drawn: [PROFILES.length, DRAWN.length], last: (PROFILES[PROFILES.length - 1] || {}).layout });
        page.fire("resize"); await ring(); look();
        TAGS.profile.clientWidth = 386; await type("run", "shaft"); look();
        for (const width of [500, 640, 780]) { TAGS.profile.clientWidth = width; page.fire("resize"); await wait(); }
        look(); await ring(); look(); await ring(); look();""")
    nothing, narrow, waiting, wide, still = seen
    assert nothing["drawn"][0] == 0                             # no run is chosen
    assert narrow["last"]["width"] == 386 and waiting["drawn"] == narrow["drawn"]
    assert wide["drawn"] == [narrow["drawn"][0] + 1, narrow["drawn"][1]] == still["drawn"]
    assert wide["last"]["width"] == 780 and 70 <= wide["last"]["height"] <= 170     # with both, plotly fits nothing by itself
    x, y = wide["last"]["xaxis"], wide["last"]["yaxis"]
    assert y["scaleanchor"] == "x" and x["constrain"] == y["constrain"] == "domain"             # still one scale for both axes
    assert (narrow["last"]["yaxis"]["scaleratio"], y["scaleratio"]) == (2, 1)       # and as large as the place allows


@needs_jsc
def test_a_profile_that_cannot_be_drawn_is_said(tmp_path):
    [seen] = visit(tmp_path, """
        const react = Plotly.react; Plotly.react = (box, ...more) => { if (box === TAGS.profile) throw new Error("no room");
          return react(box, ...more); };
        await type("run", "shaft"); tell({ note: TAGS["profile-note"].text, bands: TAGS["profile-bands"].children.length });""")
    assert "could not be drawn: no room" in seen["note"] and seen["bands"] == 7 and "Shaft" in seen["message"]


# ---------------------------------------------------------------- the field "Rate as if at"

def as_model(weight):
    """A logit that goes by the rank of the slope alone: with weight 4 the class is 4 x rank, rounded down, and at most 3."""
    step = {"clip": None, "fill": 0.4, "log": False, "share": False, "indicator": False, "mean": 0, "scale": 1}
    return {"kind": "logit", "temperature": None, "floor": 0.001, "cuts": [1, 2, 3],
            "inputs": {"slope_p90_grp_rank": step | {"weights": [weight]}}}


def as_group(n, slope):
    """The terrain of a group of n runs that are all this steep."""
    return {"n": n, "high": 500, "s": [slope] * n, "t": [slope] * n, "l": [300] * n, "v": [100] * n}


AS_IF = {"models": [as_model(4), as_model(4), as_model(0)], "columns": ["slope_p90_deg"], "min_runs": 8, "iqr_per_sd": 1.349,
         "z_limit": 4, "logit_clip": 1e-6,
         "groups": {"gA": as_group(20, 25), "gK": as_group(1255, 10), "gS": as_group(30, 40), "gT": as_group(3, 10),
                    "g-w8": as_group(12, 15)}}
HERE = {"w1": [1, 1, 1], "w2": [2, 3, 0], "w3": [0, 2, 0], "w6": [3, 0, 0], "w7": [2, 2, 0]}    # by the finished models


def with_inputs(run):
    """A made-up run with what the page needs to rate it elsewhere. Every run is 20 degrees steep."""
    if run["k"] not in HERE:
        return run
    here = {"c": HERE[run["k"]], "p": [[600 if level == own else 100 for level in range(4)] for own in HERE[run["k"]]],
            "g": [21, 500, 25, 0, 0.05, -4, None, 0.5, 0.5, 0.8, 0]}
    return run | {"wi": {"x": [20], "fixed": [[0]] * 3, "own": [20, None, 280, 100, 400], "here": here}}


AS_FILES = FILES | {"as_if": AS_IF, "w1": FILES["w1"] | {
    what: [with_inputs(run) for run in FILES["w1"][what]] for what in ("runs", "areas")}}
AS_INDEX = INDEX | {"resorts": [
    *(own | {"group": "gA"} if own["key"] == "w1" else own for own in INDEX["resorts"]),
    entry("w20", "Killington, VT", "w20", 1) | {"group": "gK", "others": ["Pico, VT"]},
    entry("w21", "Stowe, VT", "w21", 1) | {"group": "gS"}, entry("w22", "Tiny, VT", "w22", 1) | {"group": "gT"},
    entry("w23", "Closed Hill, VT", "w23", 0) | {"group": "gX", "comparable": False},
    entry("w24", "Alpha East, UT", "w24", 1) | {"group": "gA"}]}
LOOK = """
  const texts = () => ["message", "as-note", "legend", "panel-run", "panel-warnings", "note", "tiles-head", "tiles-title", "tiles",
    "judgement", "cross-title", "cross", "tiles-note", "counted-note", "list-title", "list-head", "list-note", "list", "mode-diff",
    "mode-model", "only-text"].map(id => [id, TAGS[id].text]);
  const look = () => tell({ as: TAGS.as.value, texts: Object.fromEntries(texts()), hidden: TAGS["as-note"].hidden,
    list: TAGS.list.children.map(tag => tag.children[0].text), saved: SAVED.map(([how]) => how), box: TAGS.evidence.value,
    options: TAGS.evidence.children.map(tag => [tag.text, tag.disabled]), model: TAGS.model.value,
    models: TAGS.model.children.map(tag => tag.disabled), loaded: LOADED.map(src => src.split("/")[1]) });
"""


@needs_jsc
def test_shares_of_runs_the_model_learned_from_say_so(tmp_path):
    [seen] = visit(tmp_path, """
        const hidden = () => TAGS["learned-note"].hidden, was = [hidden()];
        await set("evidence", { value: "test" }); was.push(hidden());
        await set("evidence", { value: "dev_area" }); was.push(hidden());
        await type("as", "killing"); was.push(hidden());
        tell({ was, evidence: TAGS.evidence.value });""", "#resort=w1", AS_INDEX, AS_FILES)
    assert seen["was"] == [False, True, False, True]
    assert "higher than at a resort it never saw" in " ".join(html_of().split())


SAME_MODEL = "The same finished model rates them as while the field is empty. Clear the field to go back."


def visit_as(tmp_path, story, start="#resort=w1", index=AS_INDEX, files=AS_FILES):
    return visit(tmp_path, LOOK + story, start, index, files)


@needs_jsc
def test_the_field_rates_every_run_as_if_at_another_resort(tmp_path):
    before, there, back = visit_as(tmp_path, """
        look(); await type("as", "killing"); look(); TAGS.as.fire("focus"); TAGS.as.value = ""; TAGS.as.fire("input");
        await wait(); TAGS.as.fire("blur"); look();""")
    assert before["hidden"] and before["as"] == "" and before["hash"] == "#resort=w1&model=2"
    assert there["hash"] == "#resort=w1&model=2&as=w20" and there["as"] == "Killington, VT" and not there["hidden"]
    assert there["loaded"] == ["w1.js", "as_if.js"] and there["camera"] == before["camera"]
    assert there["texts"]["as-note"] == (
        "Every run with a prediction is rated as if it lay at Killington, VT (with its neighbours: 1,255 runs and run areas). Only "
        "what it is compared with changes, not the run and not how strict that resort is. " + SAME_MODEL)
    assert set(there["names"]) & {"Rated harder by one", "Rated harder by two or more", "Same rating"} == {
        "Rated harder by one", "Rated harder by two or more", "Same rating"}          # 2 to 3, 1 to 3, 3 to 3 by candidate 2
    for name in ("texts", "names", "hash", "camera", "box", "options"):               # as if it had never been chosen
        assert back[name] == before[name], name
    assert back["loaded"] == there["loaded"] and back["saved"] == ["replace", "push", "push"]


@needs_jsc
def test_every_heading_says_there_and_here(tmp_path):
    [seen] = visit_as(tmp_path, "look();", "#resort=w1&as=w20&model=2")
    said = seen["texts"]
    assert said["legend"].startswith("Candidate 2 (F2) at Killington, VT beside its rating here")
    assert said["tiles-head"] == "The rating there beside the rating here" and said["judgement"] == ""
    assert said["tiles-title"] == ("Candidate 2 (F2): the runs of Alpha, UT as if at Killington, VT. Counted: runs mapped as "
                                   "lines.")
    assert "Same rating 1 of 4 runs" in said["tiles"] and "Rated harder 3 of 4 runs" in said["tiles"]
    assert said["cross"].startswith("Rating here There: easy There: intermediate There: advanced There: expert easy 0 0 0 1")
    assert said["cross-title"] == "Every rating here against every rating there"
    assert said["list-title"] == "Runs rated differently there"
    assert said["list-head"] == "Run Here There Difference Given there to the rating here Steepest tenth (grade)"
    assert seen["options"] == [["Runs mapped as lines: 4", False], ["Runs mapped only as areas: 1", False]]
    assert said["mode-diff"] == "rating there beside rating here" and said["mode-model"] == "rating by the model there"
    assert said["only-text"] == "Only runs rated differently there"
    keys = "The keys n and p step through the runs rated differently there, Esc clears the choice."
    assert keys in said["list-note"] and keys in said["panel-run"]
    assert "nobody rated these runs there" in said["counted-note"]
    assert "compares a run with all runs and run areas of these resorts together: Killington, VT; Pico, VT." in said["note"]
    for name, text in said.items():
        assert name in ("panel-run", "note") or "official" not in text.lower(), name
        assert "NaN" not in text and "undefined" not in text and "null" not in text, name


@needs_jsc
def test_from_one_resort_to_another_everything_follows_and_the_camera_stays(tmp_path):
    seen = visit_as(tmp_path, """
        await type("as", "killing"); await set("evidence", { value: "moved_area" }); look(); await type("as", "stowe"); look();
        await press("n"); look(); await press("n"); look(); await set("mode", { value: "model" }); look();""")
    steep, gentle, first, second, model = seen
    assert steep["list"] == ["Bowl"] and gentle["box"] == "moved"
    assert gentle["list"] == ["Shaft", "Mine", "Mine"]          # 3 to 0, 2 to 0 and 1 to 0; w6 stays easy
    assert gentle["camera"] == steep["camera"] and gentle["revision"] == steep["revision"]
    assert first["hash"] == "#resort=w1&run=w2&model=2&as=w21" and "run=w3" in second["hash"]
    assert "Stowe, VT" in gentle["texts"]["as-note"] and "neighbours" not in gentle["texts"]["as-note"]
    assert "easy" in model["names"] and not {"intermediate", "advanced", "expert"} & set(model["names"])
    assert model["texts"]["legend"].startswith("Rating by Candidate 2 (F2) at Stowe, VT")


@needs_jsc
def test_the_panel_of_a_moved_run(tmp_path):
    [seen, unrated, area, dropped] = visit_as(tmp_path, """
        look(); for (const run of ["w6", "w7", "w5"]) { await come("#as=w20&model=2&run=" + run); look(); }""",
                                              "#run=w1&as=w20&model=2")
    said = seen["texts"]["panel-run"]
    assert "Official: Intermediate. Candidate 2 (F2) at Killington, VT: Expert, two classes harder than here (Intermediate)." in said
    assert "Candidate 1 (F1) at Killington, VT: Expert . Here: Intermediate" in said and "Outlined: the official rating" in said
    assert "Candidate 3 (F3) at Killington, VT: Easy . Here: Intermediate" in said
    assert "As if at another resort Rated by the finished model, as while" in said and "Used in training" not in said
    assert "Nobody rated this run at Killington, VT, so this cannot be checked." in said
    assert "steeper than" not in said and "What changes Compared with other runs Here There" in said
    assert "Runs and run areas it is compared with, itself included 21 1,256" in said
    assert "Share of them that are less steep (steepest tenth) 0% 100%" in said     # of the others: 1 of 21 is the run itself
    assert "Too few runs to compare with no no" in said
    assert "Share of them that are less steep (steepest 100 m) not available not available" in said
    assert "Share of them that are shorter 45%" in said and "Usual steepness of these runs (steepest tenth) 25.0° 10.0°" in said
    assert seen["message"].endswith("Candidate 2 (F2) at Killington, VT: expert. Here: intermediate.")
    assert "Official: none. Candidate 2 (F2) at Killington, VT: Expert, three classes harder than here (Easy)." in (
        unrated["texts"]["panel-run"])
    assert "Mapped only as an area" in area["texts"]["panel-run"] and "What changes" in area["texts"]["panel-run"]
    assert "Official: Advanced. No prediction." in dropped["texts"]["panel-run"]
    assert "What changes" not in dropped["texts"]["panel-run"]
    assert not any("NaN" in text or "undefined" in text for view in seen_all(seen, unrated, area, dropped) for text in view)


def seen_all(*views):
    return [view["texts"].values() for view in views]


@needs_jsc
def test_the_other_resort_stays_until_it_is_the_one_that_is_shown(tmp_path):
    kept, itself = visit_as(tmp_path, """
        await type("as", "beta"); await type("resort", "alpha"); look(); await type("resort", "beta"); look();""",
                            "#resort=w1")
    assert kept["as"] == "Beta, CO" and "&as=w8" in kept["hash"]
    assert itself["resort"] == "Beta, CO" and itself["as"] == "" and itself["hash"] == "#resort=w8&model=2"
    assert itself["message"] == "This is the resort itself, so nothing is compared."


@needs_jsc
@pytest.mark.parametrize("key, words", [("x", "There is no resort x."), ("w23", "All runs of Closed Hill, VT were left "
                                         "out of the modeling, so there is nothing to compare with."),
                                        ("w1", "This is the resort itself, so nothing is compared.")])
def test_an_address_with_a_resort_that_cannot_be_chosen(tmp_path, key, words):
    [seen] = visit_as(tmp_path, "look();", f"#resort=w1&as={key}")
    assert seen["message"] == words and seen["as"] == "" and seen["hash"] == "#resort=w1&model=2" and seen["hidden"]
    assert seen["loaded"] == ["w1.js"] and "Same rating" in seen["names"]


@needs_jsc
def test_only_resorts_with_runs_to_compare_with_are_in_the_list(tmp_path):
    [seen] = visit_as(tmp_path, """TAGS.as.fire("focus"); TAGS.as.value = "vt"; TAGS.as.fire("input");
        tell({ items: TAGS["as-list"].children.map(tag => tag.text) });""")
    assert seen["items"] == ["Killington, VT", "Stowe, VT", "Tiny, VT"]


@needs_jsc
def test_two_resorts_of_one_group_and_a_resort_with_too_few_runs(tmp_path):
    same, tiny, run = visit_as(tmp_path, """look(); await type("as", "tiny"); look(); await type("run", "shaft"); look();""",
                               "#resort=w1&as=w24")
    assert same["texts"]["as-note"] == (
        "Every run with a prediction is rated as if it lay at Alpha East, UT. The models compare the runs of both resorts with the "
        "same runs, so none is rated differently there than here. " + SAME_MODEL)
    assert same["list"] == [] and "Same rating 4 of 4 runs" in same["texts"]["tiles"]
    assert ("There are too few runs there to compare with; the model then rates without a comparison."
            in tiny["texts"]["as-note"])
    assert "The model compares" not in tiny["texts"]["note"] and "The model compares" in same["texts"]["note"]
    assert tiny["list"] and "Too few runs to compare with no yes" in run["texts"]["panel-run"]
    assert "No comparison with other runs: too few runs there." in run["texts"]["panel-warnings"]
    assert "NaN" not in run["texts"]["panel-run"]


@needs_jsc
def test_without_the_file_the_page_stays_as_it_was(tmp_path):
    files = {key: own for key, own in AS_FILES.items() if key != "as_if"}
    before, after = visit_as(tmp_path, """look(); await type("as", "stowe"); look();""", files=files)
    assert after["message"].startswith("resorts/as_if.js could not be loaded.") and after["as"] == ""
    assert after["hash"] == before["hash"] and after["names"] == before["names"]
    [opened] = visit_as(tmp_path, "look();", "#resort=w1&run=w2&as=w21", files=files)
    assert opened["message"].startswith("resorts/as_if.js could not be loaded.") and opened["as"] == ""
    assert opened["hash"] == "#resort=w1&run=w2&model=2" and "Rated easier by two or more" in opened["names"]


@needs_jsc
def test_of_two_quick_choices_the_last_one_wins(tmp_path):
    [seen] = visit_as(tmp_path, """type("as", "killing"); type("as", "stowe"); await wait(); look();""")
    assert seen["as"] == "Stowe, VT" and seen["hash"].endswith("&as=w21") and "Stowe" in seen["texts"]["as-note"]
    assert seen["loaded"] == ["w1.js", "as_if.js"]
    [seen] = visit_as(tmp_path, """type("as", "killing"); type("resort", "beta"); await wait(); look();""")
    assert seen["resort"] == "Beta, CO" and seen["as"] == "Killington, VT"


@needs_jsc
def test_a_change_of_the_field_is_a_step_for_back(tmp_path):
    seen = visit_as(tmp_path, """await type("as", "killing"); const first = location.hash; await type("as", "stowe"); look();
        await come(first); look(); await come("#resort=w1&model=2"); look();""")
    assert seen[0]["saved"] == ["replace", "push", "push"] == seen[2]["saved"][:3] and "push" not in seen[2]["saved"][3:]
    assert [view["as"] for view in seen] == ["Stowe, VT", "Killington, VT", ""]


@needs_jsc
def test_a_model_that_cannot_move_a_run_gives_way_to_one_that_can(tmp_path):
    index = AS_INDEX | {"models": [own | {"movable": own["name"] != "candidate_2"} for own in INDEX["models"]]}
    files = AS_FILES | {"as_if": AS_IF | {"models": [AS_IF["models"][0], None, AS_IF["models"][2]]}}
    before, after, back = visit_as(tmp_path, """look(); await type("as", "killing"); look(); await type("run", "shaft"); look();""",
                                   index=index, files=files)
    assert before["models"] == [False] * 3 and before["model"] == "2"
    assert after["models"] == [False, True, False] and after["model"] == "1"
    assert after["message"] == "Candidate 2 (F2) can't rate runs at another resort, so Candidate 1 (F1) is shown."
    assert "Candidate 2" not in back["texts"]["panel-run"] and "Candidate 3 (F3) at Killington" in back["texts"]["panel-run"]
    none = AS_INDEX | {"models": [own | {"movable": False} for own in INDEX["models"]]}
    [seen] = visit_as(tmp_path, "look(); told[0].off = TAGS.as.disabled;", "#resort=w1&as=w20", none)
    assert seen["off"] is True and seen["as"] == "" and seen["message"] == "None of these models can rate runs at another resort."


@needs_jsc
def test_a_resort_without_any_prediction_says_so(tmp_path):
    """Its runs were all left out of the modeling, or are all held back."""
    bare = [with_inputs(run) for run in FILES["w1"]["runs"] if run["c"] is None]
    files = AS_FILES | {"w1": AS_FILES["w1"] | {"runs": bare, "areas": []}}
    seen, usual = visit_as(tmp_path, """look(); await come("#resort=w1"); look();""", "#resort=w1&as=w20", files=files)
    assert seen["texts"]["judgement"] == "No run here has a prediction, so none can be rated there." and not seen["texts"]["tiles"]
    assert usual["texts"]["judgement"].startswith("There is nothing to compare here")
