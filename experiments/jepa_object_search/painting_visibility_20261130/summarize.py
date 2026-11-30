"""Aggregate data-only. Center window is the middle 160x160 of a 320x320 view."""
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def run():
    d=load(HERE/"private/views.json")
    prior=load(HERE.parent/"most_remaining_20261130/private/14/details.json")
    objs={v:k for k,v in d["ids"].items()}
    aliases=("nearer","farther","credited")
    groups=d["historical_steps_by_anchor"]
    anchor274=int(next(k for k,v in groups.items() if 274 in v))
    assert len(d["history"])==len(groups)*5*12
    actual=d["actual"]; h=d["history"]
    def view(r,k):
        obj=r["objects"][k]
        return dict(step=r["step"],delta_yaw_left_deg=r["left"]*30,pitch_offset_deg=r["up"]*15,
                px=obj["px"],area_pct=round(obj["px"]*100/102400,3),center_px=obj["center_px"],box_320=obj["box"])
    def report(data,k):
        geos=prior["frames"]
        sets={};result={}
        for name,threshold in (("any",1),("103px",103),("512px",512),("center103px",103)):
            field="center_px" if name.startswith("center") else "px"
            valid=[r for r in data if r["objects"][k][field]>=threshold]
            by_pos={r["step"] for r in valid}
            sets[name]=len(by_pos)
            result["first_"+name]=view(min(valid,key=lambda r:(r["step"],abs(r["up"]),min(12-r["left"],r["left"]),r["left"])),k) if valid else None
        r=max(data,key=lambda x:(x["objects"][k]["px"],x["objects"][k]["center_px"],-x["step"]))
        best_c=max(data,key=lambda x:(x["objects"][k]["center_px"],x["objects"][k]["px"],-x["step"]))
        result.update(unique_positions=sets,best=view(r,k) if r["objects"][k]["px"] else None,
                      best_center=view(best_c,k) if best_c["objects"][k]["px"] else None)
        if r["objects"][k]["px"]:
            result["best_geodesic_to_official_view_m"]=round(geos[r["step"]]["dist"][objs[k]],3)
        return result
    summary={"actionable_frames":len(actual),"unique_historical_positions":len(groups),
        "included_poststep300":False,"raw_deduplication_xyz_round_decimals":5,
        "height_m":d["base_height_m"],"native_hfov":120,"native_pitch_deg":round(d["configured_pitch_deg"],2),
        "native_turn_deg":d["turn"],"extra_pitch_is_native":d["pitch_is_native"],"native_angle_samples":sum(r["up"]==0 for r in h),
        "extra_pitch_samples":sum(r["up"]!=0 for r in h),"actual_pixels_peak":{},"historical":{},"controls":{},"step274":{},"branch":{}}
    for k in aliases:
        summary["actual_pixels_peak"][k]=max(r["objects"][k]["px"] for r in actual)
        summary["historical"][k]=dict(native=report([r for r in h if not r["up"]],k),
                                      augmented=report(h,k))
        control=[r for r in d["control"] if r["for"]==k]
        best=max(control,key=lambda r:r["objects"][k]["px"])
        summary["controls"][k]=dict(reachable_views=len(control),nonzero_views=sum(r["objects"][k]["px"]>0 for r in control),
                             best_px=best["objects"][k]["px"],max_center_px=max(r["objects"][k]["center_px"] for r in control))
        sel=[r for r in h if r["step"]==anchor274]
        summary["step274"][k]=dict(actual_px=actual[274]["objects"][k]["px"],
            nearest_official_geodesic_m=round(prior["frames"][274]["dist"][objs[k]],3),
            best_native=max(r["objects"][k]["px"] for r in sel if not r["up"]),
            best_any_pitch=max(r["objects"][k]["px"] for r in sel))
    summary["branch"]={"actions":d["branch_actions"],"prefix_step":274,"rows":[]}
    for k in range(7):
        act,=[r for r in d["branch"] if r["kind"]=="branch_actual" and r["step"]==k]
        vs=[r for r in d["branch"] if r["kind"]=="branch_scan" and r["step"]==k]
        summary["branch"]["rows"].append(dict(k=k,move_next=d["branch_actions"][k],
            displacement_from_branch_start_m=round(math.dist(act["p"],d["branch"][0]["p"]),3),
            officially_reportable=act["near_labels"],nearer_actual=act["objects"]["nearer"]["px"],
            nearer_native_max=max(r["objects"]["nearer"]["px"] for r in vs if not r["up"]),
            nearer_augmented_max=max(r["objects"]["nearer"]["px"] for r in vs),
            farther_native_max=max(r["objects"]["farther"]["px"] for r in vs if not r["up"])))
    out=HERE/"summary.json"
    data=json.dumps(summary,ensure_ascii=False,indent=2)+"\n"
    if out.exists():assert out.read_text()==data
    else:out.write_text(data)


if __name__=="__main__":
    run()
