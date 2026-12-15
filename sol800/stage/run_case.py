"""Run the next frozen MOST-Bench episode with the completed Sol policy."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
OUT = STAGE / "trial19"
MODEL = "gpt-6.2-sol"
PORT = int(os.environ.get('CONFLICT_MAPPER_PORT','19143'))
CASE = 19
UPPER = OUT / "astra_upper_private"
CAPTION = OUT / "astra_caption_private"
KEYS = ("max_steps", "threshold", "instruction_policy", "seed", "action_protocol",
        "max_steps_per_target", "episode_timeout_seconds", "pool_match_threshold")


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    dest = OUT / name
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(value, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    temp.replace(dest)


def configure(mode):
    sys.path[:0] = [str(STAGE), str(ROOT / "retained_cues_20261205"),
                    str(ROOT / "astra_development_20261204")]
    import astra_completion as transport
    import receipts69

    benchmark = read(ROOT / "mapping_runtime/batch/campaigns/native_20261115/mapping_settings.json")
    os.environ.update(benchmark["environment"])
    transport.original.MODEL = transport._extended.MODEL = MODEL
    receipts69.install(transport.original)
    import protocol800
    protocol800.guard(transport,OUT)
    os.environ.update(NAV_VLM_MODEL=MODEL, NAV_CAPTION_API_MODEL=MODEL,
                      NAV_VLM_API_URL=transport.original.LOCAL_URL,
                      NAV_CAPTION_API_URL=transport.original.LOCAL_URL,
                      NAV_VLM_API_KEY=transport.original.PLACEHOLDER,
                      NAV_CAPTION_API_KEY=transport.original.PLACEHOLDER,
                      NAV_REQUIRE_CAPTION_PREFLIGHT="0", NAV_REQUIRE_DECISION_PREFLIGHT="0",
                      NAV_VLM_ENABLED="1", NAV_DEBUG_ROOT=str(OUT / "output"),
                      NAV_RUN_ID=f"case19_{mode}", VGGT_SLAM_HOST="127.0.0.1",
                      VGGT_SLAM_PORT=str(PORT), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return transport


def mapper():
    transport = configure("mapper")
    import torch
    from mapping import server
    from mapping.vllm_client import VLLMGateway

    sys.path[:0] = [str(ROOT / "appearance_surface_20261203"), str(ROOT / "door_mask_candidates_20261202")]
    from surface_mapper import install as install_surfaces
    from overlap import install as install_overlap

    install_surfaces(server.MappingServer)
    install_overlap(server.MappingServer)
    from submap_snapshot import install_submap_snapshot
    install_submap_snapshot(server.MappingServer)
    from point_bridge import install_points
    install_points(server.MappingServer)
    from projected_menu import install_projected_menu
    install_projected_menu(server.MappingServer)
    hub_load = torch.hub.load
    cache = Path(os.environ["TORCH_HOME"]) / "hub/facebookresearch_dinov2_main"
    assert (cache / "hubconf.py").is_file()

    def local_hub(repo, *args, **kwargs):
        if repo in ("facebookresearch/dinov2", "facebookresearch/dinov2:main"):
            repo = str(cache)
            kwargs["source"] = "local"
        return hub_load(repo, *args, **kwargs)

    def caption(self, payload):
        assert payload["model"] == MODEL
        from resume_documented_sol import documented
        payload=documented(payload)
        answer = transport.original.mapper_post(payload, CAPTION, context={"case": CASE})
        return self._extract_text(answer)

    torch.hub.load = local_hub
    VLLMGateway._post_with_retry = caption
    sys.argv = ["mapping.server", "--host", "127.0.0.1", "--port", str(PORT)]
    server.main()


def install_motion_policy(agent, physics):
    from room_exit_survey import install_room_survey
    from relook_budget import install_relook_budget
    from early_appearance import activate
    activate(agent)
    from reliability_identity import activate_identity
    activate_identity(agent)
    from unselected_relook import install_unselected_relook
    install_unselected_relook(agent)
    from same_snapshot_relook import install_same_snapshot
    install_same_snapshot(agent)
    agent._room_camera_hfov = float(physics.sim_sensors.rgb.hfov)
    install_room_survey(agent)
    from reacquire_relook import install_reacquire
    install_reacquire(agent)
    from preserve_relook_evidence import install_evidence_retention
    install_evidence_retention(agent)
    from sightline_relook import install_sightline_relook
    install_sightline_relook(agent)
    install_relook_budget(agent)
    from queued_relook import install_queued_relook
    install_queued_relook(agent)
    from obstacle_detour import install_obstacle_detour
    install_obstacle_detour(agent,physics.sim_sensors.depth,physics)
    from capture_geometry import install_capture_geometry
    install_capture_geometry(agent,physics.sim_sensors)
    from bounded_view import install_bounded_view
    install_bounded_view(agent)
    sys.path[:0] = [str(ROOT / "identity_stage4_geometry/provider"),
                    str(ROOT / "jepa_reid_v21/association")]
    from native_metric_anchor import install_native_metric_anchor
    install_native_metric_anchor(agent)
    from observed_report import install_observed_report
    install_observed_report(agent)
    from history_observation_review import install_history_observation_review
    install_history_observation_review(agent)
    from conflict_view import install
    install(agent)
    from instance_priority import install_priority
    install_priority(agent)
    from origin_guard import install_origin
    install_origin(agent)
    from surface_rebind import install_rebind
    install_rebind(agent)
    from evidence_rooms import record_sensors,record_rooms
    record_sensors(agent)
    from exit_memory import install_observer,install_search
    install_observer(agent)
    if not os.getenv('CONFLICT_PREFIX_STEPS'):
        from progress_leg import install_progress
        install_progress(agent)
        from metric_passage import install_passage
        install_passage(agent)
        record_rooms(agent,enabled=True)
        install_search(agent)
        from area_evidence import install_area
        install_area(agent)
        from local_side import install_landing
        install_landing(agent)
        from visual_approach import install_approach
        install_approach(agent)
        from arrival_scope import install_scope
        install_scope(agent)
        from panel_evidence import install_support
        install_support(agent)
        from coobjects import install_coobjects
        install_coobjects(agent)


def policy():
    transport = configure("policy")
    import numpy as np
    from habitat.config import read_write
    from decision.vlm import VLMDecisionClient
    from evaluation.main import run_eval
    import protocol800
    protocol800.install()
    from evaluation.main.evaluator import episode_step_budget, evaluate

    sys.path[:0] = [str(ROOT / name) for name in (
        "native_color_authority_20261203/full", "native_color_authority_20261203",
        "native_pending_dispatch_20261203/full", "claim_fixed_budget_audit_20261201")]
    from guard_color import install_guard
    from common import case, evidence
    from episode import capture, rgb_sha
    from room_exit_survey import coverage_scan
    from color_authority_agent import ColorAuthorityAgent
    from persistent_revisit import PersistentRevisit

    color_guard = install_guard()
    from frozen_source import frozen_case
    row = frozen_case(CASE)
    cfg = read(STAGE/"protocol800.json")["manifest"]["arguments"]
    assert cfg["max_steps"]==800 and cfg["threshold"]==.25
    source = Path(cfg["dataset_dir"]) / row["episode_id"].split("_ep")[0]
    files = [source / (name + ".json") for name in ("episodes", "queries", "goals")]
    dataset = run_eval.load_custom_dataset(*map(str, files), goal_type=cfg["goal_type"])
    item, = [candidate for candidate in dataset.episodes if candidate.episode_id == row["episode_id"]]
    dataset.episodes = [item]
    settings = run_eval.load_habitat_config(cfg["config"])
    run_eval.configure_hm3d_scene_root(settings, Path(cfg["scene_root"]))
    run_eval.attach_resolved_scene_paths(dataset, Path(cfg["scene_root"]))
    with read_write(settings.habitat.simulator):
        settings.habitat.simulator.scene = item.scene_id
    from evaluation.main.evaluator import required_target_count
    assert item.target_mode=="many" and required_target_count("many",item.target_object_ids,target_count=item.target_count)==row["quota"]
    assert all(len(item.view_points[int(i)]) for i in item.target_object_ids)
    assert episode_step_budget(item, cfg["max_steps"], cfg["max_steps_per_target"]) == 800
    save("protocol_private.json", dict(case=CASE, quota=row["quota"], action_budget=800, model=MODEL,
         provider="apiyi", protocol_version="paper_B2_B3_800",
         episode_hash=sha256(item.episode_id.encode()).hexdigest(),
         dataset_hashes={f.name: sha256(f.read_bytes()).hexdigest() for f in files}))
    env = run_eval.Env(settings)
    actions = []
    notes = []
    default = VLMDecisionClient.from_env.__func__

    def make_client(cls):
        from resume_documented_sol import install
        return install(transport.make_client(default(cls), UPPER),transport)

    try:
        with patch.object(VLMDecisionClient, "from_env", classmethod(make_client)):
            args = SimpleNamespace(**{"log_actions": False, "log_action_limit": 100,
                                         "save_api_images_dir": None, **cfg})
            agent = run_eval.make_agent("color_authority_agent:ColorAuthorityAgent", env.action_space, args)
        assert type(agent) is ColorAuthorityAgent and agent.vlm.model == MODEL
        assert agent.vlm.enabled and agent.decision_loop.chat_fn.__self__ is agent.vlm
        agent.__class__ = type("RetainedSolAgent", (PersistentRevisit, ColorAuthorityAgent), {})
        agent.decision_loop.tools["commit_candidates"] = agent._tool_commit_candidates
        import route_owner
        route_owner.install(agent)
        structured = agent.vlm.chat_json

        def chat_json(prompt, *args, **kwargs):
            if "json" not in prompt.lower():
                prompt += "\nReturn one JSON object."
            return structured(prompt, *args, **kwargs)

        agent.vlm.chat_json = chat_json

        def act(obs):
            assert obs.episode_id == item.episode_id and int(obs.step_count) == len(actions)
            state = env.sim.get_agent(0).get_state()
            pose = [state.position.tolist(), state.rotation.components.tolist()]
            if not actions:
                assert np.allclose(state.position, item.start_position, atol=1e-4)
                store = agent.instance_store
                assert not (store.observations or store.nodes or store.report_claims or agent._proposal_queue)
                save("start_private.json", dict(case=CASE, sol_bound_to_decision=True,
                    native_start=True, empty_map_and_memory=True, rgb_sha=rgb_sha(obs.rgb)))
            else:
                notes.append(dict(action_number=len(actions), action=actions[-1],
                                  post_pose=pose, post_rgb=rgb_sha(obs.rgb)))
            if not actions:
                install_motion_policy(agent, settings.habitat.simulator.agents.main_agent)
                from level_branches import install as install_level_branches
                from adaptive_exploration import install as install_adaptive
                install_level_branches(agent)
                install_adaptive(agent)
                from enable_review import enable
                missing = enable(agent)
                if missing:
                    raise RuntimeError("Required review interfaces missing: "+str(missing))
                from repeated_review import RepeatedReview
                assert isinstance(agent, RepeatedReview)
                save("active_review.json",dict(enabled=True, step=len(actions), missing=missing))
                save("start_live.json",dict(case=CASE, model=MODEL, first_action=1, archived_actions=0,
                                            camera_hfov=agent._room_camera_hfov))
            transport.raise_if_paused(UPPER, CAPTION)
            import floor_resume, cue_handoff, report_archive
            report_archive.install(agent)
            floor_resume.install(agent)
            cue_handoff.install(agent)
            agent._guard_return_view = True
            floor_resume.before(agent, obs)
            from identity_guard import install as install_identity_guard, IdentityGuard
            if not actions:
                install_identity_guard(agent)
                from surface_evidence import install as install_surface_evidence
                install_surface_evidence(agent)
                save("activated.json",dict(cut=0,installed=True,claims=len(agent.instance_store.report_claims),pending=len(getattr(agent,'_dup_ledger',{}))))
            assert isinstance(agent,IdentityGuard)
            protocol800.replay_check(OUT,actions,notes,obs,rgb_sha)
            action = int(type(agent).act(agent,obs))
            protocol800.replay_check(OUT,actions,notes,obs,rgb_sha,action)
            transport.raise_if_paused(UPPER, CAPTION)
            actions.append(action)
            save("executed_actions_private.json", actions)
            save("actual_feedback_private.json", notes)
            save("progress_private.json", dict(case=CASE, actions=len(actions), budget=800,
                                           reports=len(agent.instance_store.report_claims), model=MODEL))
            return action

        agent.act = act
        from agents.nav_agent import NavAgent
        from obstacle_detour import guard_native_target
        try:
            with patch.object(NavAgent, "_nav_action", guard_native_target(NavAgent._nav_action)), \
                 patch.object(NavAgent, "_handle_scan", coverage_scan(NavAgent._handle_scan)):
                episode, = evaluate(env, dataset, agent, **{k: cfg[k] for k in KEYS})["episodes"]
        except transport.original.AstraRunBlocked:
            save("finished.json", dict(case=CASE, official_natural_end=False, actions=len(actions),
                                      reason="model_transport_incomplete"))
            raise
        except Exception as error:
            save("finished.json", dict(case=CASE, official_natural_end=False, actions=len(actions),
                                      reason="engineering_exception", error=type(error).__name__))
            raise
        else:
            assert len(actions) == episode["steps_taken"] and episode["max_steps_budget"] == 800
            assert episode["required_target_count"] == row["quota"] and not color_guard["denied"]
            assert [i for i, action in enumerate(actions) if action == 6] == [r["step"] for r in episode["report_events"]]
            assert len(notes) + 1 == len(actions)
            state = env.sim.get_agent(0).get_state()
            final_rgb = env.sim.get_sensor_observations()["rgb"]
            notes.append(dict(action_number=len(actions), action=actions[-1],
                              post_pose=[state.position.tolist(), state.rotation.components.tolist()],
                              post_rgb=rgb_sha(final_rgb)))
            save("actual_feedback_private.json", notes)
            save("official_episode_private.json", episode)
            save("finished.json", dict(case=CASE, official_natural_end=True, actions=len(actions)))
        finally:
            save("decision_evidence_private.json", capture(agent))
            run_eval._close_policy(agent)
    finally:
        env.close()


if __name__ == "__main__":
    os.umask(0o077)
    {"mapper": mapper, "policy": policy}[sys.argv[1]]()
