"""Five original MOST-Nav receipts versus five fixed-horizon JEPA receipts; anonymous summaries only."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
AUDIT=ROOT/"claim_fixed_budget_audit_20261201"
REG=ROOT/"registered_instance_audit_20261201"
sys.path.insert(0,str(AUDIT))
from common import CASES,FIXED,case,digest,evidence,put,read,receipt_for
from score import analyze,paired

PROFILES=("native","fixed_jepa")
NAMES={"native":"原版 MOST-Nav","fixed_jepa":"固定 300 步 JEPA"}
LOCK="6881398594142902d94a071e6b5fb5b3e3833b3e35e9d5de71f455bcc0847db0"
CERT=FIXED/"native_jepa5_receipts.json"


def source_registration(prof,c,ep,r):
    src=read(REG/"private"/prof/(str(c["ordinal"])+".json"))
    assert src["sha"]==r["result_sha256"]
    all_new=set();all_bound=set();strict=registered_credit=unresolved=0
    assert len(src["rows"])==len(ep["report_events"])
    for row,event in zip(src["rows"],ep["report_events"]):
        new=set(row["new"]);near=set(row["near"])
        assert row["step"]==event["step"] and new==set(event["new_targets"]) and near==set(event["near_targets"])
        bound=row["registered_unique_eligible"]
        if bound is not None:all_bound.add(bound)
        matched=bound is not None and bound in new
        registered_credit+=matched
        if row["strict_registered_credited"]:
            assert row["all_sources_verified"] and matched and near==new=={bound}
            strict+=1
        unresolved+=not row["all_sources_verified"]
        all_new.update(new)
    assert all_new==set(ep["reached_targets"])
    return dict(strict_source_registration=strict,source_supported_unique=len(all_bound),
                registered_source_and_credit_in_episode=len(all_bound&all_new),
                unambiguous_source_bound_to_new_credit_events=registered_credit,
                reports_without_complete_source_proof=unresolved)


def collect(final=True):
    if final:
        rows=read(CERT)
        assert len(rows)==5 and {(r["ordinal"],r["arm"]) for r in rows}=={(n,"jepa") for n in CASES}
        cert={r["ordinal"]:r for r in rows}
        assert digest(FIXED/"jepa/lock.json")==LOCK
    groups={};totals={};pairs={};counts={}
    for n,label in CASES.items():
        c=case(n);data={};episodes={}
        for p in PROFILES:
            files=[receipt_for(p,c),AUDIT/f"private/{p}/case_{n}.json",REG/f"private/{p}/{n}.json"]
            if not all(f.is_file() for f in files):
                if final:raise ValueError("missing independently verified "+p+" receipt")
                continue
            r,path,ep=evidence(p,c);a=analyze(p,c);a.update(source_registration(p,c,ep,r))
            episodes[p]=ep
            if p=="fixed_jepa" and final:
                v=cert[n]
                assert v["accepted"] and v["window_model_verified"] and v["release_verified"]
                assert v["fixed_budget"]==r["evidence"]["fixed_budget"] and v["steps"]==a["steps"]==300
                assert v["found"]==a["credited"] and v["fp"]==a["official_fp"] and v["duplicate"]==a["official_repeat"]
                attempts=sorted((FIXED/"jepa"/"attempts"/"second"/c["episode_id"]).glob("*/started.json"))
                accepted=[entry for entry in attempts if read(entry)["run_id"]==r["run_id"]]
                assert len(accepted)==1 and not (accepted[0].parent/"quarantined.json").is_file()
                quarantined=sum((entry.parent/"quarantined.json").is_file() for entry in attempts)
                assert len(attempts)==1+quarantined
                a.update(accepted_attempts=1,engineering_quarantines=quarantined,started_attempts=len(attempts))
            data[p]=a
        groups[label]=data
        if len(data)==2:
            a,b=(episodes[k] for k in PROFILES)
            for k in ("goal_text","sensor_hfov","sensor_width","sensor_height","required_target_count"):
                assert a[k]==b[k]
            for k in ("start_position","start_rotation","target_object_ids","target_positions","view_points"):
                assert a["paper"]["episode_definition"][k]==b["paper"]["episode_definition"][k]
            pairs[label]=paired(c,*PROFILES)
    for p in PROFILES:
        rr=[g[p] for g in groups.values() if p in g]
        counts[p]=len(rr)
        totals[p]={k:sum(r[k] for r in rr) for k in ("steps","quota","annotated","credited","capped_credited","official_success",
            "actionable_near","moderate_along","credited_precredit_moderate","credited_seen_on_frame_lower","credited_seen_on_frame_upper",
            "strict_source_registration","source_supported_unique","reports","reports_adding_new","official_fp","official_repeat")}
    if final:assert counts=={"native":5,"fixed_jepa":5} and totals["fixed_jepa"]["steps"]==1500
    return dict(audited=counts,by_task=groups,totals=totals,paired_instances=pairs)


def markdown(s):
    if s["audited"]!={"native":5,"fixed_jepa":5}:raise ValueError("partial results cannot become a final report")
    text=["# 原版 MOST-Nav 和固定 300 步 JEPA 的五任务对照","",
          "| 任务（配额 / 标注数） | 原版实际步数 | 原版看清 / 官方找到 | JEPA 步数 | JEPA 看清 / 官方找到 | JEPA 首次被拦截结束 | 截断前找到 / 继续后新找到 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for label,by in s["by_task"].items():
        a,b=[by[k] for k in PROFILES];t=b["first_suppressed_stop_step"]
        stop="未触发" if t is None else f"第 {t+1} 个动作"
        more="—" if t is None else f"{b['same_path_prefix_credit']} / {b['additional_after_suppressed_stop']}"
        text.append(f"| {label}（{a['quota']}/{a['annotated']}） | {a['steps']} | {a['moderate_along']} / {a['credited']} | {b['steps']} | {b['moderate_along']} / {b['credited']} | {stop} | {more} |")
    text+=["","“看清”表示同一实例在 320 × 320 语义图的同一连续片段中，有两种不同相机位姿达到 103 个目标像素。"
        "“官方找到”是按原评测器获得新增分数的不同实例数；一次近距离报告可能同时获得多个实例分数。","",
        "| 方法 | 完成任务 / 5 | 实际步数 | 看清 / 官方找到 | 到过可上报距离 | 首次获分前已看清 | 首次获分当帧可见，下界–上界 | 严格登记与获分一致 | 官方误报 / 重复 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in PROFILES:
        a=s["totals"][p];text.append(f"| {NAMES[p]} | {a['official_success']} / 5 | {a['steps']} | {a['moderate_along']} / {a['credited']} | {a['actionable_near']} | {a['credited_precredit_moderate']} | {a['credited_seen_on_frame_lower']}–{a['credited_seen_on_frame_upper']} | {a['strict_source_registration']} | {a['official_fp']} / {a['official_repeat']} |")
    text+=["","| 任务 | 原版获分前已看清 / 严格登记 | JEPA 获分前已看清 / 严格登记 | 两侧都找到 / 仅原版 / 仅 JEPA |",
        "|---|---:|---:|---:|"]
    for label,by in s["by_task"].items():
        a,b=[by[k] for k in PROFILES];d=s["paired_instances"][label]
        text.append(f"| {label} | {a['credited_precredit_moderate']} / {a['strict_source_registration']} | {b['credited_precredit_moderate']} / {b['strict_source_registration']} | {d['both']} / {d['only_before']} / {d['only_after']} |")
    a,b=(s["totals"][p] for p in PROFILES)
    eligible=[by["fixed_jepa"] for by in s["by_task"].values() if by["fixed_jepa"]["first_suppressed_stop_step"] is not None]
    gain=sum(row["additional_after_suppressed_stop"] for row in eligible)
    text+=["",f"原版累计执行 {a['steps']} 步，固定预算版执行 {b['steps']} 步。在后者的同一条实际轨迹上，有 {len(eligible)} 个任务触发了提前结束意图，拦截后又找到 {gain} 个此前未获分的实例。首次被拦截的动作及之后的动作仅计入继续段。其他任务没有可以截断的结束意图。","",
        "严格登记要求上报的来源图、目标框和采样点共同指向同一实例，且报告时只有它在合格范围内并获得新增分数。当帧可见性独立使用与归档 RGB 对齐的 1280 × 1280 标签图。只进入合格范围，或只在别的时刻看过，均不足以证明登记正确。误报与重复可能重叠。","",
        "原版保留各自的真实结束时间。两套系统的上层决策、行走轨迹和实际动作数可能不同。跨系统的整屋差值描述最终表现；同轨迹截断说明允许继续探索后拿到多少新增分，两项都无法单独证明 JEPA 训练造成了差异。","","[逐任务匿名汇总](results.json) · [终止规则](../claim_fixed_budget_20261201/README.md)"]
    return ("\n".join(text)+"\n").encode()
