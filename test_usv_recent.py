"""Numerical and integration checks for the two 2025 USV adaptations."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from usv_data import Episode, FEATURE_VERSION, STATE_DIM, replay, write_json, read_json
import usv_offline as offline
from usv_policy import parser, train_policy, compare
import train_offline_policies as batch_train


def test_next_actions_stop_at_each_episode_boundary():
    episodes = [Episode(np.zeros((3, 4), np.float32),
                        np.array([[a, 0], [a+1, 0]], np.float32),
                        np.zeros(2, np.float32), np.array([0, end]))
                for a, end in ((1, 1), (10, 2))]
    data = replay(episodes, dict(state_mean=0, state_std=1))
    assert 'next_action' in data, 'TD3-AWR needs an observed next action'
    np.testing.assert_array_equal(data['next_action'][:, 0], [2, 0, 11, 0])
    np.testing.assert_array_equal(data['next_action_valid'], [1, 0, 1, 0])


def test_cosine_expectile_matches_density_vectors_without_underflow():
    assert hasattr(offline, 'cosine_expectile')
    p, b = torch.tensor([1., 2., 4.]), torch.tensor([4., 2., 1.])
    expected = torch.dot(p, b) / (p.norm() * b.norm())
    actual = offline.cosine_expectile(p.log()-10000, b.log()-20000)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    assert offline.cosine_expectile(p.log(), p.log()).item() == pytest.approx(.999)
    assert offline.cosine_expectile(torch.tensor([0., -10000]), torch.tensor([-10000., 0.])).item() == pytest.approx(.001)


def test_td3awr_objective_uses_advantage_weights_and_action_sum():
    assert hasattr(offline, 'td3awr_actor_loss')
    config = dict(actor_bc=.1, awr_temperature=3.)
    prediction = torch.tensor([[1., 2.], [2., 3.]], requires_grad=True)
    actions = torch.zeros_like(prediction)
    q = torch.tensor([2., 4.], requires_grad=True)
    q_data = torch.tensor([100., 0.], requires_grad=True)
    value = torch.tensor([0., 0.], requires_grad=True)
    loss = offline.td3awr_actor_loss(q, prediction, actions, q_data, value, config)
    expected = -1. + .1 * (100.*5. + 13.) / 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert q_data.grad is None and value.grad is None
    assert q.grad.tolist() == pytest.approx([-1/6, -1/6])


def toy_batch():
    torch.manual_seed(7)
    return dict(state=torch.randn(8, 4), next_state=torch.randn(8, 4),
                action=torch.rand(8, 2)*1.8-.9, reward=torch.ones(8),
                terminal=torch.zeros(8), next_action=torch.zeros(8, 2),
                next_action_valid=torch.ones(8))


@pytest.mark.parametrize('algorithm', ['td3awr', 'cosiql'])
def test_recent_updates_mask_terminal_and_reload_actor(algorithm):
    assert algorithm in offline.ALGORITHMS
    torch.manual_seed(42)
    a = offline.OfflineAgent(4, algorithm, 'cpu', width=16)
    if algorithm == 'cosiql':
        a.pretrain_behavior(toy_batch())
        a.finish_behavior_pretraining()
    b = deepcopy(a)
    batch = toy_batch()
    batch['terminal'].fill_(1)
    other = deepcopy(batch)
    other['next_state'] *= 100
    other['next_action'] += 100
    torch.manual_seed(88)
    logs = a.update(batch)
    torch.manual_seed(88)
    b.update(other)
    for x, y in zip(a.critic.parameters(), b.critic.parameters()):
        torch.testing.assert_close(x, y)
    assert all(np.isfinite(v) for v in logs.values())
    for _ in range(3):
        assert all(np.isfinite(v) for v in a.update(batch).values())
    restored = offline.OfflineAgent(4, algorithm, 'cpu', width=16)
    restored.actor.load_state_dict(a.actor.state_dict())
    np.testing.assert_array_equal(a.action(batch['state']), restored.action(batch['state']))
    assert np.abs(a.action(batch['state'])).max() <= 1


def test_cosiql_behavior_requires_pretraining_and_stays_frozen():
    assert 'cosiql' in offline.ALGORITHMS
    a = offline.OfflineAgent(4, 'cosiql', 'cpu', width=16)
    batch = toy_batch()
    with pytest.raises(ValueError, match='pretrain'):
        a.update(batch)
    before = [p.clone() for p in a.behavior.parameters()]
    loss = a.pretrain_behavior(batch)
    assert np.isfinite(loss)
    assert any(not torch.equal(x, y) for x, y in zip(before, a.behavior.parameters()))
    a.finish_behavior_pretraining()
    frozen = [p.clone() for p in a.behavior.parameters()]
    for _ in range(2):
        logs = a.update(batch)
        assert .001 <= logs['expectile'] <= .99901
    assert all(torch.equal(x, y) for x, y in zip(frozen, a.behavior.parameters()))
    assert all(not p.requires_grad and p.grad is None for p in a.behavior.parameters())


@pytest.mark.parametrize('algorithm', ['td3awr', 'cosiql'])
def test_recent_recurrent_mixed_update(algorithm):
    assert algorithm in offline.ALGORITHMS
    ep = Episode(np.zeros((4, STATE_DIM), np.float32),
                 np.array([[.1,.2], [.3,.4], [.5,.6]], np.float32),
                 np.zeros(3, np.float32), np.array([0,0,2]))
    data = replay([ep], dict(state_mean=0, state_std=1))
    batch = offline.sample_batch(data, data, 4, .5, np.random.default_rng(2), 'cpu', 2)
    a = offline.OfflineAgent(STATE_DIM, algorithm, 'cpu', width=16, recurrent=True)
    if algorithm == 'cosiql':
        a.pretrain_behavior(batch)
        a.finish_behavior_pretraining()
    for _ in range(2):
        assert all(np.isfinite(v) for v in a.update(batch).values())
    assert a.action(batch['state']).shape == (4, 2)


def test_td3awr_masks_unobserved_next_action_penalty():
    assert hasattr(offline, 'td3awr_continuation')
    q = torch.tensor([5., 5.])
    result = offline.td3awr_continuation(q, torch.ones(2, 2), torch.zeros(2, 2),
                                       torch.tensor([1., 0.]), .1)
    torch.testing.assert_close(result, torch.tensor([4.8, 5.]))


@pytest.mark.parametrize('algorithm', ['td3awr', 'cosiql'])
def test_train_cli_checkpoint_roundtrip(tmp_path, algorithm):
    cache = tmp_path / 'cache'
    cache.mkdir()
    from usv_data import FEATURE_VERSION
    write_json(cache / 'manifest.json', dict(feature_version=FEATURE_VERSION, cache_id='fixture',
                                            splits=dict(train=['one.npz'])))
    ep = Episode(np.zeros((4, STATE_DIM), np.float32),
                 np.array([[.1,.2], [.3,.4], [.5,.6]], np.float32),
                 np.zeros(3, np.float32), np.array([0,0,2]))
    ep.save(cache / 'one.npz')
    path = tmp_path / 'policy.pt'
    argv = ['train-policy', '--cache', str(cache), '--algorithm', algorithm,
            '--out', str(path), '--steps', '2', '--batch-size', '4', '--device', 'cpu', '--seed', '11']
    if algorithm == 'cosiql':
        argv.extend(['--behavior-steps', '2'])
    args = parser().parse_args(argv)
    train_policy(args)
    ckpt = torch.load(path, weights_only=True)
    assert 'batch' not in ckpt and ckpt['seed'] == 11
    assert ckpt['algorithm_config'] == offline.algorithm_config(
        algorithm, dict(behavior_steps=2) if algorithm == 'cosiql' else None)
    assert ckpt['algorithm_version'] == 'usv-2025-v1'
    restored = offline.OfflineAgent(STATE_DIM, algorithm, 'cpu', recurrent=True,
                                    config=ckpt['algorithm_config'])
    restored.actor.load_state_dict(ckpt['actor'])


def test_compare_rejects_different_recent_configuration(tmp_path):
    paths = []
    for arm, temperature in (('real', 3.), ('mixed', 10.)):
        d = dict(algorithm='td3awr', policy_seed=11, eval_seed=10011, cache_id='same',
                 policy_steps=2, batch_size=4, horizon=2, unity='fixture', time_scale=1.,
                 mix=0 if arm == 'real' else .5, synthetic=None if arm == 'real' else 'same',
                 algorithm_config=dict(awr_temperature=temperature), algorithm_version='usv-2025-v1',
                 episodes=[dict(outcome='success', steps=2, episode_return=10)])
        p = tmp_path / (arm+'.json')
        write_json(p, d)
        paths.append(p)
    with pytest.raises(ValueError, match='algorithm_config'):
        compare(SimpleNamespace(results=paths, out=tmp_path/'comparison.json'))


@pytest.mark.parametrize('algorithm,config', [
    ('td3awr', dict(actor_bc=-1)), ('td3awr', dict(critic_bc=float('nan'))),
    ('td3awr', dict(awr_temperature=0)), ('cosiql', dict(behavior_steps=0)),
    ('cosiql', dict(tau_min=.9999)), ('cosiql', dict(tau_max=1.)),
])
def test_invalid_recent_configuration_fails_early(algorithm, config):
    assert hasattr(offline, 'algorithm_config')
    with pytest.raises(ValueError):
        offline.algorithm_config(algorithm, config)


@pytest.mark.parametrize("mix", ["0", "0.5", "1"])
def test_offline_run_trains_and_evaluates_one_configuration(tmp_path, monkeypatch, mix):
    policy_dir = tmp_path / "shared policy exports"
    monkeypatch.setattr(batch_train, "OFFLINE_RUNS", policy_dir)
    cache = tmp_path / "input features"
    cache.mkdir()
    write_json(cache / "manifest.json", {})
    synthetic = tmp_path / "generated trajectories"
    if mix != "0":
        synthetic.mkdir()
        write_json(synthetic / "manifest.json", {"align_steps": 10000})
    name = f"align-10000-mix-{mix}-td3awr-seed-11"
    checkpoint = policy_dir / f"{name}.pt"
    output = policy_dir / "eval" / f"{name}.json"
    argv = ["--align", "10000", "--mix", mix, "--algorithm", "td3awr", "--seed", "11",
            "--features", str(cache)]
    if mix != "0":
        with pytest.raises(SystemExit) as error:
            batch_train.main(argv)
        assert error.value.code == 2
        argv.extend(["--synthetic", str(synthetic), "--policy-dir", str(policy_dir)])
    calls = []
    monkeypatch.setenv("DISPLAY", ":99")

    def run_step(command, **kwargs):
        args = parser().parse_args(command[3:])
        calls.append(args.stage)
        assert args.seed == 11
        if args.stage == "train-policy":
            assert kwargs.get("env") is None
            assert args.out == checkpoint
            assert args.cache == cache
            assert args.mix == float(mix)
            assert args.synthetic == (synthetic if mix != "0" else None)
            with pytest.raises(SystemExit) as error:
                batch_train.main(argv)
            assert error.value.code == 2
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text("trained")
        else:
            assert kwargs["env"]["DISPLAY"] == ":0"
            assert args.checkpoint == checkpoint
            assert checkpoint.read_text() == "trained"
            assert args.out == output
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, {})

    monkeypatch.setattr(batch_train.subprocess, "run", run_step)
    assert batch_train.main(argv) == 0
    assert calls == ["train-policy", "evaluate"]
    calls.clear()
    assert batch_train.main(argv) == 0
    assert not calls
    output.unlink()
    assert batch_train.main(argv) == 0
    assert calls == ["evaluate"]


@pytest.mark.parametrize("mix", [0., 1.])
@pytest.mark.parametrize("burn_in", [0, 2])
def test_step_sampler_only_uses_source_with_positive_weight(mix, burn_in):
    ep = Episode(np.zeros((3, STATE_DIM), np.float32),
                 np.zeros((2, 2), np.float32),
                 np.array([5., 5.], np.float32), np.array([0, 2]))
    stats = dict(state_mean=0., state_std=1.)
    data = replay([ep], stats)
    real, synthetic = (data, None) if mix == 0 else (None, data)
    batch = offline.sample_batch(real, synthetic, 4, mix, np.random.default_rng(3), "cpu", burn_in)
    assert batch["reward"].tolist() == [5.] * 4


def test_cli_rejects_unrelated_algorithm_options_before_reading_cache(tmp_path):
    args = parser().parse_args(['train-policy', '--cache', str(tmp_path/'missing'),
        '--algorithm', 'iql', '--actor-bc', '.1', '--out', str(tmp_path/'out.pt')])
    with pytest.raises(ValueError, match='Unsupported'):
        train_policy(args)
