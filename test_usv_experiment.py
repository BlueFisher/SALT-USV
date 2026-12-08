from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from usv_data import OBS_NAMES, STATE_DIM, Episode, load_qwen, read_json, replay, windows, write_json
from usv_cli import resolve_model_dir
from usv_offline import OfflineAgent, sample_batch
from usv_finetune import parser as finetune_parser
from usv_policy import compare, evaluate_episode, evaluate_round, parser as policy_parser
from usv_saft import TrajectoryModel, batch_windows, rollout


def example():
    state = np.arange(6 * 50, dtype=np.float32).reshape(6, 50) / 300
    return Episode(state, np.zeros((5, 2), np.float32),
                   np.arange(5, dtype=np.float32), np.array([0, 0, 0, 0, 2]))


@pytest.mark.parametrize("script,blocked,commands", [
    ("usv_finetune.py", "usv_offline", ("prepare", "train-generator", "generate")),
    ("usv_policy.py", "usv_saft", ("train-policy", "evaluate", "compare")),
])
def test_stage_entry_points_are_independent(script, blocked, commands):
    path = Path(__file__).with_name(script)
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import runpy, sys; script, blocked = sys.argv[1:]; "
         "sys.modules[blocked] = None; sys.argv = [script, '--help']; "
         "runpy.run_path(script, run_name='__main__')",
         str(path), blocked],
        cwd=path.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert all(command in result.stdout for command in commands)


@pytest.mark.parametrize("stage,required", [
    ("prepare", ["--out", "features"]),
    ("evaluate", ["--algorithm", "cosiql"]),
])
def test_machine_paths_must_be_supplied(stage, required):
    parser = finetune_parser() if stage == "prepare" else policy_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args([stage, *required])
    assert error.value.code == 2


@pytest.mark.parametrize("stage,required", [
    ("train-generator", ["--cache", "features", "--out", "adapter.pt"]),
    ("generate", ["--cache", "features", "--checkpoint", "adapter.pt", "--out", "synthetic"]),
    ("evaluate", ["--checkpoint", "actor.pt", "--unity", "build/sim.x86_64",
                  "--advanced-sac", "repos/Advanced-SAC", "--out", "eval.json"]),
])
def test_stages_accept_a_local_model_override(stage, required):
    parser = policy_parser() if stage == "evaluate" else finetune_parser()
    args = parser.parse_args([stage, *required, "--model", "local weights/qwen"])
    assert args.model == Path("local weights/qwen")


def test_model_override_relocates_artifacts(tmp_path):
    weights = tmp_path / "local weights"
    weights.mkdir()
    old = tmp_path / "unmounted drive" / "Qwen"
    assert resolve_model_dir(weights, str(old)) == str(weights.resolve())
    assert resolve_model_dir(None, str(weights)) == str(weights.resolve())
    with pytest.raises(FileNotFoundError, match="--model"):
        resolve_model_dir(None, str(old))


@pytest.mark.parametrize("device,bf16_supported,training,expected_dtype", [
    ("cpu", None, False, "auto"),
    ("cuda:1", False, False, torch.float16),
    ("cuda:1", False, True, torch.float32),
    ("cuda:1", True, True, "auto"),
])
def test_qwen_load_precision_follows_device(monkeypatch, device, bf16_supported, training, expected_dtype):
    from contextlib import nullcontext

    from transformers import Qwen3VLForConditionalGeneration

    def use_device(selected):
        assert selected == torch.device(device)
        return nullcontext()

    def native_bf16(*, including_emulation):
        assert bf16_supported is not None and not including_emulation
        return bf16_supported

    monkeypatch.setattr(torch.cuda, "device", use_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", native_bf16)
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "from_pretrained",
                        lambda path, **kwargs: (path, kwargs))

    assert load_qwen("local weights", device, training=training) == (
        "local weights", {"local_files_only": True, "dtype": expected_dtype})


def test_window_history_and_last_observation():
    episode = example()
    chunks = list(windows([episode], 3, 1))
    batch = batch_windows(chunks, "cpu")
    assert batch["mask"].tolist() == [[True, True, True], [False, True, True]]
    assert batch["prev_reward"][1].tolist() == [1, 2, 3]
    torch.testing.assert_close(batch["next_state"][1, -1], torch.from_numpy(episode.state[-1]))
    assert batch["status"][1, -1] == 2


def test_positive_mix_cannot_silently_sample_only_real():
    transitions = example().transitions()
    with pytest.raises(ValueError, match="synthetic rows"):
        sample_batch(transitions, transitions, 1, .5, np.random.default_rng(3), "cpu")


@pytest.mark.parametrize("algorithm", ["td3bc", "iql", "awac"])
def test_recurrent_update_uses_episode_history(algorithm):
    def episode(offset):
        state = np.zeros((3, STATE_DIM), np.float32)
        state[:, 36] = np.arange(offset, offset + 3)
        return Episode(state, np.array([[.1, .2], [.3, .4]], np.float32),
                       np.zeros(2, np.float32), np.array([0, 2]))

    data = replay([episode(0), episode(10)], dict(state_mean=0, state_std=1))
    batch = sample_batch(data, data, 16, .5, np.random.default_rng(3), "cpu", burn_in=2)
    history = batch["state"]
    next_history = batch["next_state"]
    rows = torch.arange(16)
    current = history.observations[rows, history.last, 36]
    following = next_history.observations[rows, next_history.last, 36]
    torch.testing.assert_close(current - history.observations[:, 0, 36], history.last.float())
    torch.testing.assert_close(following, current + 1)
    torch.testing.assert_close(history.previous_actions[:, 0], torch.zeros(16, 2))
    torch.testing.assert_close(next_history.previous_actions[rows, next_history.last], batch["action"])
    agent = OfflineAgent(STATE_DIM, algorithm, "cpu", recurrent=True)
    for _ in range(2):
        assert all(np.isfinite(value) for value in agent.update(batch).values())
    assert agent.action(history).shape == (16, 2)


def test_evaluation_reads_wrapper_step_attributes():
    behavior = "USV?team=0"
    ids = {behavior: [0]}
    obs = {behavior: [np.zeros((1, 2), np.float32)]}
    decision = SimpleNamespace(ma_agent_ids=ids, ma_obs_list=obs,
                               ma_last_reward={behavior: [-.005]})
    empty = SimpleNamespace(ma_agent_ids={behavior: []})
    terminal = SimpleNamespace(ma_agent_ids=ids, ma_last_reward={behavior: [10.]},
                               ma_max_reached={behavior: [False]})
    steps = iter(((decision, empty, False), (None, terminal, False)))
    env = SimpleNamespace(reset=lambda config: (ids, obs), step=lambda *actions: next(steps))
    actor = SimpleNamespace(action=lambda state: np.zeros((1, 2), np.float32))
    result = evaluate_episode(env, lambda x: x, actor, dict(state_mean=0, state_std=1),
                              behavior, horizon=3)
    assert result == dict(steps=2, outcome="success", episode_return=9.995)


def test_parallel_evaluation_tracks_actions_across_staggered_decisions():
    behavior = "USV?team=0"

    def frame(ids, values, rewards, interrupted=None):
        return SimpleNamespace(ma_agent_ids={behavior: ids},
                               ma_obs_list={behavior: [np.asarray(values, dtype=np.float32).reshape(-1, 1)]},
                               ma_last_reward={behavior: rewards},
                               ma_max_reached={behavior: interrupted})

    empty = frame([], [], [])
    ticks = iter([
        (frame([20], [21], [-.25]), empty, False),
        (frame([20, 10], [22, 11], [-.25, .25]), empty, False),
        (frame([10, 20], [99, 23], [0., -.25]), frame([10], [12], [1.0], [False]), False),
        (frame([10], [99], [0.]), frame([20], [24], [-1.0], [True]), True),
    ])
    action_batches = []
    history_lengths = []

    def step(_, actions):
        action_batches.append(actions[behavior])
        return next(ticks)

    def action(history):
        count = len(history.last)
        history_lengths.append((history.last + 1).tolist())
        if history_lengths[-1] == [3, 2]:
            torch.testing.assert_close(history.observations[0, :, 0], torch.tensor([20., 21., 22.]))
            torch.testing.assert_close(history.previous_actions[1, :2], torch.tensor([[0., 0.], [10., 0.]]))
        values = history.observations[torch.arange(count), history.last, 0].numpy()
        return np.column_stack((values, np.zeros_like(values)))

    env = SimpleNamespace(reset=lambda config: ({behavior: [10, 20]}, frame([10, 20], [10, 20], []).ma_obs_list),
                          step=step)
    result = evaluate_round(env, lambda x: x, SimpleNamespace(action=action, device="cpu"),
                            dict(state_mean=0, state_std=1), behavior, horizon=5, burn_in=2,
                            trajectory_paths=[None, None])
    assert result == [dict(steps=2, outcome="success", episode_return=1.25),
                      dict(steps=4, outcome="truncated", episode_return=-1.75)]
    assert history_lengths == [[1, 1], [2], [3, 2], [3]]
    np.testing.assert_array_equal(action_batches[0], [[10., 0.], [20., 0.]])
    np.testing.assert_array_equal(action_batches[1], [[21., 0.]])
    np.testing.assert_array_equal(action_batches[2], [[22., 0.], [11., 0.]])
    np.testing.assert_array_equal(action_batches[3], [[0., 0.], [23., 0.]])


@pytest.mark.parametrize("flags,expected", [([], False), (["--save-episodes"], True)])
def test_evaluation_episode_save_option(flags, expected):
    args = policy_parser().parse_args([
        "evaluate", "--checkpoint", "actor.pt", "--unity", "sim.x86_64",
        "--advanced-sac", "asac", "--out", "result.json", *flags])
    assert args.save_episodes is expected


@pytest.mark.parametrize("save_episodes,seeded", [(False, False), (True, False), (False, True)])
def test_evaluation_optional_trajectories(tmp_path, monkeypatch, save_episodes, seeded):
    import types
    import usv_policy as policy

    behavior = "USV?team=0"
    ids = {behavior: [0]}
    shapes = [(6, 6), (3, 84, 84), (3, 84, 84), (7,)]
    obs = {behavior: [np.zeros((1, *shape), np.float32) for shape in shapes]}
    terminal = SimpleNamespace(ma_agent_ids=ids, ma_obs_list=obs,
                               ma_last_reward={behavior: [1.]},
                               ma_max_reached={behavior: [False]})
    closed = []
    env = SimpleNamespace(reset=lambda config: (ids, obs),
                          step=lambda *actions: (None, terminal, True),
                          close=lambda: closed.append(True))
    wrapper = types.ModuleType("algorithm.env_wrapper.unity_wrapper")
    wrapper.UnityWrapper = lambda **kw: env
    preprocessor = types.ModuleType("envs.usv.usv_search.obs_preprocessor")
    preprocessor.ObsPreprocessor = lambda env: SimpleNamespace(
        init=lambda: ({behavior: OBS_NAMES}, {behavior: shapes}, None,
                      {behavior: []}, {behavior: 2}),
        _preprocess_obs=lambda sensors: sensors)
    monkeypatch.setitem(sys.modules, wrapper.__name__, wrapper)
    monkeypatch.setitem(sys.modules, preprocessor.__name__, preprocessor)
    monkeypatch.setattr(policy.torch, "load", lambda *a, **kw: dict(
        feature_version=policy.FEATURE_VERSION, algorithm="iql", actor={},
        stats=dict(state_mean=torch.tensor(0.), state_std=torch.tensor(1.)), seed=987, steps=1, batch_size=1,
        cache_id="test", synthetic=None, mix=0))
    monkeypatch.setattr(policy, "OfflineAgent", lambda *a, **kw: SimpleNamespace(
        actor=SimpleNamespace(load_state_dict=lambda state: None),
        action=lambda state: np.zeros((1, 2), np.float32)))
    monkeypatch.setattr(policy, "resolve_model_dir", lambda *a: "model")
    monkeypatch.setattr(policy, "ObservationEncoder",
                        lambda *a: lambda *sensors: np.zeros((1, STATE_DIM), np.float32))
    unity = tmp_path / "sim"
    unity.touch()
    (tmp_path / "asac" / "mlagents_envs").mkdir(parents=True)
    output = tmp_path / "nested" / "result.json"
    checkpoint = tmp_path / ("iql-2-real.pt" if save_episodes else "actor.pt")
    if seeded:
        checkpoint = tmp_path / "runs" / "align" / "policies" / "iql-seed-1-real.pt"
        checkpoint.parent.mkdir(parents=True)
        output = checkpoint.parent.parent / "eval" / "iql-seed-1-real.json"
        monkeypatch.setattr(policy, "OFFLINE_RUNS", tmp_path / "runs")
        monkeypatch.setattr(policy, "resolve_seed", lambda value: 12345 if value is None else value)
    checkpoint.touch()
    args = policy_parser().parse_args([
        "evaluate", "--algorithm", "iql", "--checkpoint", checkpoint.name if seeded else str(checkpoint),
        "--unity", str(unity), "--advanced-sac", str(tmp_path / "asac"), "--episodes", "2",
        *([] if seeded else ["--out", str(output), "--seed", "10001"]),
        *(["--save-episodes"] if save_episodes else [])])
    monkeypatch.syspath_prepend(str(tmp_path))
    policy.evaluate_policy(args)
    result = policy.read_json(output)
    assert result["checkpoint"] == str(checkpoint)
    if seeded:
        assert result["policy_seed"] == 1 and result["eval_seed"] == 12345
        assert "batch" not in result
    else:
        assert result["batch"] == (2 if save_episodes else 1)
        assert "policy_seed" not in result and "eval_seed" not in result
    assert closed == [True]
    assert len(result["episodes"]) == 2
    for episode in result["episodes"]:
        assert episode["outcome"] == "success" and episode["steps"] == 1
        if save_episodes:
            with np.load(output.parent / episode["trajectory"], allow_pickle=False) as trace:
                assert trace["action"].shape == (1, 2)
        else:
            assert "trajectory" not in episode
    assert (output.parent / "trajectories").exists() is save_episodes
    assert result["trajectory_format"] == (1 if save_episodes else None)


@pytest.mark.parametrize("end", ["terminal", "interrupted", "horizon"])
def test_evaluation_saves_raw_trajectory_with_final_observation(tmp_path, end):
    behavior = "USV?team=0"
    ids = {behavior: [7]}
    buffers = [np.full((1, 2), sensor / 10, np.float32) for sensor in range(4)]
    obs = {behavior: buffers}
    empty = SimpleNamespace(ma_agent_ids={behavior: []})
    calls = 0

    def step(_, actions):
        nonlocal calls
        np.testing.assert_allclose(actions[behavior], [[calls + .25, -.5]])
        calls += 1
        for sensor, buf in enumerate(buffers):
            buf[:] = calls + sensor / 10
        result = SimpleNamespace(ma_agent_ids=ids, ma_obs_list=obs,
                                 ma_last_reward={behavior: [calls * .5]},
                                 ma_max_reached={behavior: [end == "interrupted"]})
        if calls == 2 and end != "horizon":
            return None, result, True
        return result, empty, False

    env = SimpleNamespace(reset=lambda config: (ids, obs), step=step)
    actor = SimpleNamespace(action=lambda state: np.array([[state[0, 0] + .25, -.5]], np.float32))
    path = tmp_path / "episode.npz"
    result = evaluate_episode(env, lambda bbox, *_: bbox, actor, dict(state_mean=0, state_std=1),
                              behavior, horizon=2, trajectory_path=path)
    assert result["episode_return"] == 1.5 and result["steps"] == 2
    with np.load(path, allow_pickle=False) as trace:
        for sensor, name in enumerate(OBS_NAMES):
            np.testing.assert_allclose(trace[name][:, 0], np.arange(3) + sensor / 10)
        np.testing.assert_array_equal(trace["agent_id"], [7, 7, 7])
        np.testing.assert_allclose(trace["action"], [[.25, -.5], [1.25, -.5]])
        np.testing.assert_allclose(trace["reward"], [.5, 1.])
        for key, final in dict(done=True, terminated=end == "terminal",
                               truncated=end != "terminal", unity_done=end != "horizon",
                               unity_interrupted=end == "interrupted", horizon_reached=end == "horizon",
                               all_envs_done=end != "horizon").items():
            np.testing.assert_array_equal(trace[key], [False, final])


def test_compare_rejects_inconsistent_synthetic_source(tmp_path):
    paths = []
    for seed in (1, 2):
        for mix in (0., .5):
            result = dict(algorithm="iql", policy_seed=seed, eval_seed=seed, cache_id="same",
                          policy_steps=2, batch_size=4, horizon=2, unity="fixture", time_scale=1.,
                          mix=mix, synthetic=f"synthetic-{seed}" if mix else None,
                          episodes=[dict(outcome="success", steps=2, episode_return=10.)])
            path = tmp_path / f"{seed}-{mix}.json"
            write_json(path, result)
            paths.append(path)
    with pytest.raises(ValueError, match="inconsistent settings"):
        compare(SimpleNamespace(results=paths, out=tmp_path / "summary.json"))


def test_compare_groups_evaluations_by_batch(tmp_path):
    paths = []
    for batch in (1, 2, 3):
        for mix in (0., .5):
            result = dict(algorithm="iql", batch=batch, cache_id="same", policy_steps=2,
                          batch_size=4, horizon=2, unity="fixture", time_scale=1.,
                          mix=mix, synthetic="synthetic" if mix else None,
                          episodes=[dict(outcome="success", steps=2, episode_return=batch + mix)])
            path = tmp_path / f"{batch}-{mix}.json"
            write_json(path, result)
            paths.append(path)
    output = tmp_path / "summary.json"
    compare(SimpleNamespace(results=paths, out=output))
    summary = read_json(output)
    assert [pair["batch"] for pair in summary["pairs"]] == [1, 2, 3]
    assert summary["mixed_minus_real"]["iql"]["mean_return"] == dict(mean=.5, sd=0., n_batches=3)


@pytest.mark.parametrize("algorithm", ["td3bc", "iql", "awac"])
def test_offline_updates_and_terminal_mask(algorithm):
    episode = example()
    rng = np.random.default_rng(3)
    batch = sample_batch(episode.transitions(), episode.transitions(), 16, .5, rng, "cpu")
    assert batch["terminal"].sum() == 0
    assert batch["state"].shape == (16, 50)
    agent = OfflineAgent(50, algorithm, "cpu", width=16)
    before = [p.clone() for p in agent.actor.parameters()]
    for _ in range(2):
        assert all(np.isfinite(value) for value in agent.update(batch).values())
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters()))
    assert agent.action(episode.state[:1]).shape == (1, 2)


def test_small_qwen_gradient_and_rollout():
    from transformers import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    cfg = Qwen3VLTextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                           head_dim=16, rope_parameters={"rope_type": "default", "rope_theta": 10000,
                                                         "mrope_section": [2, 3, 3]})
    model = TrajectoryModel(Qwen3VLTextModel(cfg), torch.tensor([1, 2]), 50, 8, rank=2)
    episode = example()
    batch = batch_windows(list(windows([episode], 3, 1)), "cpu")
    loss, _ = model.loss(batch, torch.ones(3))
    loss.backward()
    assert torch.isfinite(loss)
    assert any("lora_b" in k and p.grad is not None and p.grad.abs().sum() > 0
               for k, p in model.named_parameters())
    model.eval()
    with torch.no_grad():
        before = model(batch)[0]
        batch["action"] += 1
        torch.testing.assert_close(before[:, 0], model(batch)[0][:, 0])
        model.status_head.weight.zero_()
        model.status_head.bias.copy_(torch.tensor([10., 0., 0.]))
        progress = []
        generated, capped = rollout(model, episode.state[0], 3, 0., 1., np.zeros(50), np.ones(50),
                                    progress=lambda step, horizon: progress.append((step, horizon)))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert len(generated.state) == len(generated.action) + 1
    assert capped and generated.status.tolist() == [0, 0, 2]
    assert np.isfinite(generated.state).all()
