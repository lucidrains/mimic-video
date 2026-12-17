import pytest
param = pytest.mark.parametrize

import torch

@param('model_output_clean', (False, True))
@param('train_time_rtc', (False, True))
@param('action_stats_given', (False, True))
@param('condition_tokens_given', (False, True))
def test_mimic_video(
    model_output_clean,
    train_time_rtc,
    action_stats_given,
    condition_tokens_given,
):
    from mimic_video.mimic_video import MimicVideo, sample_flow_times

    video_hiddens = torch.randn(2, 64, 77)
    video_mask = torch.randint(0, 2, (2, 64)).bool()

    action_mean_std = None
    if action_stats_given:
        action_mean_std = torch.ones((2, 20))

    advantage_ids = task_ids = None
    if condition_tokens_given:
        advantage_ids = torch.randint(0, 2, (2,))
        task_ids = torch.randint(0, 3, (2,))

    mimic_video = MimicVideo(
        256,
        depth = 4,
        action_mean_std = action_mean_std,
        dim_video_hidden = 77,
        train_time_rtc = train_time_rtc,
        train_time_rtc_max_delay = 4,
        num_advantage_ids = 2,
        num_task_ids = 3,
        model_output_clean = model_output_clean
    )

    actions = torch.randn(2, 32, 20)

    joint_state = torch.randn(2, 32)

    forward_kwargs = dict(video_hiddens = video_hiddens, context_mask = video_mask, joint_state = joint_state, advantage_ids = advantage_ids, task_ids = task_ids)

    loss = mimic_video(actions = actions, **forward_kwargs)

    assert loss.numel() == 1
    assert not torch.isnan(loss) # ensure sampled times never nan

    # ensure sampled times are truncated at 0.999, never nan

    times = mimic_video.sample_time_fn(sample_flow_times(1000, s = mimic_video.sample_time_s))
    assert not torch.isnan(times).any()
    assert times.max() <= mimic_video.sample_time_s

    flow = mimic_video(actions = actions, **forward_kwargs, time = torch.tensor([0.5, 0.5]))

    assert flow.shape == actions.shape

@param('prev_action_chunk', (False, True))
@param('cross_attend_multiple', (False, True))
@param('num_video_viewpoints', (1, 2))
@param('video_attn_mask', (None, 2, torch.tensor([True, False])))
def test_e2e(
    prev_action_chunk,
    cross_attend_multiple,
    num_video_viewpoints,
    video_attn_mask
):
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.cosmos_predict import CosmosPredictWrapper

    if cross_attend_multiple:
        extract_layer = [19, 20]
        extracted_video_layer_indices = [0, 1] # first layer attends to 19, second to 20
    else:
        extract_layer = 19
        extracted_video_layer_indices = None

    video_wrapper = CosmosPredictWrapper(
        extract_layer = extract_layer,
        random_weights = True,
        tiny = True,
    )

    model = MimicVideo(
        256,
        video_wrapper,
        depth = 2,
        extracted_video_layer_indices = extracted_video_layer_indices,
        num_video_viewpoints = num_video_viewpoints
    )

    num_views = (num_video_viewpoints,) if num_video_viewpoints > 1 else ()
    video = torch.rand(1, *num_views, 5, 3, 16, 16)

    actions = torch.randn(1, 32, 20)

    joint_state = torch.randn(1, 32)

    mask_kwargs = {}
    if isinstance(video_attn_mask, int):
        mask_kwargs.update(context_frames = video_attn_mask)
    elif video_attn_mask is not None:
        mask_kwargs.update(video_frames_mask = video_attn_mask)

    loss = model(
        video = video,
        actions = actions,
        joint_state = joint_state,
        prompts = 'put the package on the conveyer belt',
        **mask_kwargs
    )

    loss.backward()

    prefix_action_chunk = None
    if prev_action_chunk:
        prefix_action_chunk = torch.randn(1, 4, 20)

    pred_actions = model.sample(
        video = video,
        joint_state = joint_state,
        prompts = 'pass the butter',
        prefix_action_chunk = prefix_action_chunk,
        steps = 1,
        **mask_kwargs
    )

    assert pred_actions.shape == (1, 32, 20)

def test_video_frames_mask():
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.cosmos_predict import CosmosPredictWrapper

    video_wrapper = CosmosPredictWrapper(
        extract_layer = 1,
        random_weights = True,
        tiny = True
    )

    model = MimicVideo(256, video_wrapper, depth = 2)

    video = torch.rand(2, 17, 3, 16, 16) # 17 pixel frames - the tiny vae compresses temporally by 4x, so 5 latent frames
    joint_state = torch.randn(2, 32)
    actions = torch.randn(2, 32, 20)

    # whole video as context - attend to all video tokens

    loss = model(
        prompts = 'pass the butter',
        video = video,
        actions = actions,
        joint_state = joint_state
    )

    loss.backward()

    # leading 9 pixel frames as observed context - kept clean during training, everything else denoised

    loss = model(
        prompts = 'pass the butter',
        video = video,
        actions = actions,
        joint_state = joint_state,
        context_frames = 9
    )

    loss.backward()

    # same, in the general per-latent-frame form

    loss = model(
        prompts = 'pass the butter',
        video = video,
        actions = actions,
        joint_state = joint_state,
        video_frames_mask = torch.tensor([True, True, True, False, False])
    )

    loss.backward()

    # reactive sampling - conditioned on the observed context only

    pred_actions = model.sample(
        prompts = 'pass the butter',
        video = video[:1],
        joint_state = joint_state[:1],
        steps = 1,
        context_frames = 9
    )

    assert pred_actions.shape == (1, 32, 20)

def test_multiple_embodiments():
    from mimic_video.mimic_video import MimicVideo

    model = MimicVideo(
        dim = 256,
        dim_video_hidden = 64,
        dim_action = (20, 7),
        dim_joint_state = (32, 16),
        depth = 2
    )

    video_hiddens = torch.randn(2, 16, 64)

    # train a batch of actions for each body, with its own action and proprioception dims

    for body_id in range(2):
        joint_state = torch.randn(2, model.embodiment_joint_state_dims[body_id])
        actions = torch.randn(2, 32, model.embodiment_action_dims[body_id])

        loss = model(actions = actions, joint_state = joint_state, video_hiddens = video_hiddens, body_id = body_id)
        loss.backward()

        assert loss.numel() == 1

    # generation for each body returns the proper action dim

    for body_id in range(2):
        joint_state = torch.randn(1, model.embodiment_joint_state_dims[body_id])

        sampled = model.sample(
            steps = 2,
            joint_state = joint_state,
            video_hiddens = video_hiddens[:1],
            body_id = body_id,
            disable_progress_bar = True
        )

        assert sampled.shape == (1, 32, model.embodiment_action_dims[body_id])

@param('action_stats_given', (False, True))
def test_action_to_noise_latents(action_stats_given):
    from mimic_video.mimic_video import MimicVideo

    action_mean_std = torch.ones((2, 20)) if action_stats_given else None

    model = MimicVideo(
        dim = 256,
        dim_video_hidden = 64,
        depth = 2,
        model_output_clean = False,
        action_mean_std = action_mean_std
    )

    actions = torch.randn(2, 32, 20)
    joint_state = torch.randn(2, 32)
    video_hiddens = torch.randn(2, 16, 64)

    # reverse flow ode - action to noise latent

    latents = model.action_to_noise_latents(
        actions,
        steps = 2,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        disable_progress_bar = True
    )

    assert latents.shape == actions.shape

    # latents feed right back into sampling

    sampled = model.sample(
        steps = 2,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        noise_latents = latents,
        disable_progress_bar = True
    )

    assert sampled.shape == actions.shape

def test_flow_dagger():
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.flow_dagger import FlowDagger

    model = MimicVideo(
        dim = 256,
        dim_video_hidden = 64,
        depth = 2,
        model_output_clean = False
    )

    video_hiddens = torch.randn(4, 16, 64)
    joint_state = torch.randn(4, 32)
    expert_actions = torch.randn(4, 32, 20)

    # action inversion round trips back to the expert actions

    noise_latents = model.action_to_noise_latents(
        expert_actions,
        steps = 4,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        disable_progress_bar = True
    )

    recon = model.sample(
        steps = 4,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        noise_latents = noise_latents,
        disable_progress_bar = True
    )

    assert (recon - expert_actions).abs().mean() < 1e-2

    # flow dagger - regress the actor onto inverted expert latents

    dagger = FlowDagger(model, inversion_steps = 4)

    loss = dagger(
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        actions = expert_actions,
        disable_progress_bar = True
    )

    loss.backward()

    # train the actor on the precomputed targets, as from a replay buffer

    targets = noise_latents.detach()

    optimizer = torch.optim.Adam(dagger.actor.parameters(), lr = 1e-3)

    initial_loss = dagger(
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        noise_latents = targets
    ).item()

    for _ in range(64):
        loss = dagger(
            video_hiddens = video_hiddens,
            joint_state = joint_state,
            noise_latents = targets
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss * 0.5

    # sample from the learned noise latents

    sampled, sampled_latents = dagger.sample(
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        steps = 4
    )

    assert sampled.shape == expert_actions.shape
    assert sampled_latents.shape == noise_latents.shape

    # reuse the same actor network as flow steering

    from mimic_video.flow_steering import FlowSteering

    steering = FlowSteering(model, use_minto = False, use_hl_gauss = False)
    dagger = FlowDagger(model, steering = steering, inversion_steps = 4)

    assert dagger.actor is steering.actor

    loss = dagger(
        video_hiddens = video_hiddens,
        joint_state = joint_state,
        noise_latents = targets
    )

    loss.backward()

    actor_grads = [p.grad for p in dagger.actor.parameters() if p.grad is not None]
    assert len(actor_grads) > 0
    assert all(not torch.isnan(g).any() for g in actor_grads)

def test_lora_e2e():
    import os
    import shutil
    from torch.utils.data import Dataset
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.cosmos_predict import CosmosPredictWrapper

    class DummyRobotDataset(Dataset):
        def __len__(self): return 1
        def __getitem__(self, _):
            return torch.rand(9, 3, 16, 16), torch.randint(0, 1000, (32,))

    save_path = './cosmos-lora-test'
    if os.path.exists(save_path):
        shutil.rmtree(save_path)

    # 1. setup video wrapper and finetune to get a lora

    video_wrapper = CosmosPredictWrapper(
        extract_layers = [1, 2],
        random_weights = True,
        tiny = True
    )

    video_wrapper.finetune(
        DummyRobotDataset(),
        save_path = save_path,
        epochs = 1
    )

    # 2. instantiate new wrapper with the trained lora_path

    lora_wrapper = CosmosPredictWrapper(
        extract_layers = [1, 2],
        random_weights = True,
        tiny = True,
        lora_path = save_path
    )

    # 3. mimic video integration

    model = MimicVideo(
        dim = 256,
        video_predict_wrapper = lora_wrapper,
        depth = 2,
        extracted_video_layer_indices = [0, 1]
    )

    # 4. dummy states and actions

    video = torch.rand(1, 5, 3, 16, 16)
    joint_state = torch.randn(1, 32)
    actions = torch.randn(1, 32, 20)

    # 5. training forward pass

    loss = model(
        prompts = 'a task',
        video = video,
        actions = actions,
        joint_state = joint_state
    )

    loss.backward()
    assert loss.numel() == 1

    # 6. inference sampling

    sampled_actions = model.sample(
        prompts = 'the final task',
        video = video,
        joint_state = joint_state,
        steps = 2
    )

    assert sampled_actions.shape == (1, 32, 20)

    # cleanup

    if os.path.exists(save_path):
        shutil.rmtree(save_path)

@param('use_minto', (False, True))
@param('expectile_tau', (0.1, 0.5))
@param('n_step_returns', (False, True))
@param('use_hl_gauss', (False, True))
def test_latent_steering(use_minto, expectile_tau, n_step_returns, use_hl_gauss):
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.cosmos_predict import CosmosPredictWrapper
    from mimic_video.flow_steering import FlowSteering

    video_wrapper = CosmosPredictWrapper(
        extract_layer = 1,
        random_weights = True,
        tiny = True
    )

    # mimic video

    model = MimicVideo(256, video_wrapper, depth = 2)

    # wrap model with diffusion steering

    model = FlowSteering(model, use_minto = use_minto, expectile_tau = expectile_tau, use_hl_gauss = use_hl_gauss)

    # states

    video = torch.rand(2, 5, 3, 16, 16) # 5 frames, 3 channels, 16 x 16

    joint_state = torch.randn(2, 32)
    rewards = torch.randn(2, 4) if n_step_returns else torch.randn(2)

    # action

    actions = torch.randn(2, 32, 20)
    noise_latents = torch.randn(2, 32, 20)

    # training

    loss, (actor_loss, outer_critic_loss, inner_critic_loss) = model(
        prompts = [
            'put the package on the conveyer belt',
            'pass the butter'
        ],
        actions = actions,
        noise_latents = noise_latents,
        video = video,
        joint_state = joint_state,
        next_video = video,
        next_joint_state = joint_state,
        rewards = rewards
    )

    loss.backward()

    # ... after much training

    actions, noise_latents = model.sample(
        prompts = 'peel the orange',
        video = video[:1],
        joint_state = joint_state[:1],
        steps = 2
    )

    assert actions.shape == (1, 32, 20)

@param('n_step_returns', (False, True))
@param('done', (False, True))
def test_q_planning(n_step_returns, done):
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.cosmos_predict import CosmosPredictWrapper
    from mimic_video.q_planning import QPlanner

    video_wrapper = CosmosPredictWrapper(
        extract_layer = 1,
        random_weights = True,
        tiny = True
    )

    model = MimicVideo(256, video_wrapper, depth = 2)

    planner = QPlanner(model)

    video = torch.rand(2, 5, 3, 16, 16) # 5 frames, 3 channels, 16 x 16

    joint_state = torch.randn(2, 32)

    actions = torch.randn(2, 32, 20)
    next_actions = torch.randn(2, 32, 20)
    rewards = torch.randn(2, 4) if n_step_returns else torch.randn(2)

    done_mask = None
    if done:
        done_mask = torch.randint(0, 2, (2, 4)).bool() if n_step_returns else torch.randint(0, 2, (2,)).bool()

    # training - SARSA style, bootstrapping on the behavior next actions

    critic_loss = planner(
        prompts = [
            'put the package on the conveyer belt',
            'pass the butter'
        ],
        video = video,
        joint_state = joint_state,
        actions = actions,
        next_video = video,
        next_joint_state = joint_state,
        next_actions = next_actions,
        rewards = rewards,
        done = done_mask
    )

    critic_loss.backward()

    # planning - repeat the video hiddens across candidate actions, score with the critic, softmax weighted sum

    candidate_actions = torch.randn(1, 8, 32, 20)
    video_hiddens = torch.randn(1, 64, 16)
    context_mask = torch.ones(1, 64).bool()

    planned_actions, weights, q_values = planner.plan(
        prompts = 'peel the orange',
        candidate_actions = candidate_actions,
        joint_state = joint_state[:1],
        video_hiddens = video_hiddens,
        context_mask = context_mask,
        return_all = True
    )

    assert planned_actions.shape == (1, 32, 20)
    assert weights.shape == (1, 8)
    assert q_values.shape == (1, 8)
    assert torch.allclose(weights.sum(), torch.tensor(1.))
    assert q_values.min() >= 0. and q_values.max() <= 1. # hl gauss bins on [0, 1]

    # argmax mode

    planned_actions = planner.plan(
        prompts = 'peel the orange',
        candidate_actions = candidate_actions,
        joint_state = joint_state[:1],
        video_hiddens = video_hiddens,
        context_mask = context_mask,
        mode = 'argmax'
    )

    assert planned_actions.shape == (1, 32, 20)

def test_state_autoencoder():
    from mimic_video.mimic_video import MimicVideo, exists

    dim_video_hidden = 77
    seq_len = 64

    autoencoder_kwargs = dict(
        enc_depth = 2,
        dec_depth = 2,
        max_seq_len = seq_len,
        dim_latent = 32
    )

    video_hiddens = torch.randn(2, seq_len, dim_video_hidden)
    video_mask = torch.randint(0, 2, (2, seq_len)).bool()

    mimic_video = MimicVideo(
        256,
        dim_video_hidden = dim_video_hidden,
        state_autoencoder = autoencoder_kwargs
    )

    actions = torch.randn(2, 32, 20)
    joint_state = torch.randn(2, 32)

    forward_kwargs = dict(video_hiddens = video_hiddens, context_mask = video_mask, joint_state = joint_state)

    loss = mimic_video(actions = actions, **forward_kwargs)
    loss.backward()

    assert loss.numel() == 1

    state_tokens = mimic_video.get_state_tokens(video_hiddens)
    assert state_tokens.shape == (2, 32)

    # test return_rl_token during sample

    sampled_actions, rl_token = mimic_video.sample(
        steps = 2,
        batch_size = 2,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        return_rl_token = True,
        disable_progress_bar = True
    )

    assert sampled_actions.shape == (2, 32, 20)
    assert exists(rl_token)

def test_joint_latent_dynamics():
    from mimic_video.mimic_video import MimicVideo

    mimic_video = MimicVideo(
        dim = 256,
        dim_video_hidden = 77,
        has_joint_latent_dynamics = True
    )

    video_hiddens = torch.randn(2, 64, 77)
    video_mask = torch.ones((2, 64)).bool()

    actions = torch.randn(2, 32, 20)
    joint_state = torch.randn(2, 32)
    next_joint_state = torch.randn(2, 32)

    # 1. get the target latent from the next state at time = 0

    _, intermediates = mimic_video(
        actions = actions,
        video_hiddens = video_hiddens,
        context_mask = video_mask,
        joint_state = next_joint_state,
        return_intermediates = True,
        time = 0
    )

    next_joint_state_latent = intermediates.joint_state_latent

    # 2. train the current state using the target latent

    loss, intermediates = mimic_video(
        actions = actions,
        video_hiddens = video_hiddens,
        context_mask = video_mask,
        joint_state = joint_state,
        next_joint_state_latent = next_joint_state_latent,
        return_intermediates = True
    )

    loss.backward()

    assert loss.numel() == 1
    assert intermediates.losses.joint_latent_dynamics > 0.

def test_mimic_video_unreduced_loss():
    from mimic_video.mimic_video import MimicVideo

    batch_size = 4
    mimic_video = MimicVideo(
        dim = 256,
        dim_video_hidden = 77,
        has_joint_latent_dynamics = True
    )

    video_hiddens = torch.randn(batch_size, 64, 77)
    video_mask = torch.ones((batch_size, 64)).bool()

    actions = torch.randn(batch_size, 32, 20)
    joint_state = torch.randn(batch_size, 32)
    next_joint_state = torch.randn(batch_size, 32)

    # get next joint state latent
    _, intermediates = mimic_video(
        actions = actions,
        video_hiddens = video_hiddens,
        context_mask = video_mask,
        joint_state = next_joint_state,
        return_intermediates = True,
        time = 0
    )
    next_joint_state_latent = intermediates.joint_state_latent

    noise_latents = torch.randn_like(actions)

    # 1. unreduced loss
    torch.manual_seed(42)
    loss_unreduced, intermediates_unreduced = mimic_video(
        actions = actions,
        video_hiddens = video_hiddens,
        context_mask = video_mask,
        joint_state = joint_state,
        next_joint_state_latent = next_joint_state_latent,
        noise_latents = noise_latents,
        return_unreduced_loss = True,
        return_intermediates = True
    )

    assert loss_unreduced.shape == (batch_size,)
    assert intermediates_unreduced.losses.flow.shape == (batch_size,)
    assert intermediates_unreduced.losses.joint_latent_dynamics.shape == (batch_size,)

    # 2. reduced loss
    torch.manual_seed(42)
    loss_reduced, intermediates_reduced = mimic_video(
        actions = actions,
        video_hiddens = video_hiddens,
        context_mask = video_mask,
        joint_state = joint_state,
        next_joint_state_latent = next_joint_state_latent,
        noise_latents = noise_latents,
        return_unreduced_loss = False,
        return_intermediates = True
    )

    assert loss_reduced.ndim == 0
    assert torch.allclose(loss_unreduced.mean(), loss_reduced, atol = 1e-4)

@param('body_cond_mode', ('none', 'embedding', 'external'))
def test_body_cond(body_cond_mode):
    from mimic_video.mimic_video import MimicVideo

    init_kwargs = dict(dim = 256, dim_video_hidden = 64)

    forward_kwargs = dict(
        actions = torch.randn(2, 32, 20),
        joint_state = torch.randn(2, 32),
        video_hiddens = torch.randn(2, 16, 64)
    )

    if body_cond_mode == 'embedding':
        init_kwargs.update(num_body_ids = 3)
    elif body_cond_mode == 'external':
        init_kwargs.update(dim_body_cond = 32)
        forward_kwargs.update(body_cond = torch.randn(2, 32))

    model = MimicVideo(**init_kwargs)

    loss = model(**forward_kwargs)
    loss.backward()
    assert loss.numel() == 1

    flow = model(**forward_kwargs, time = torch.tensor([0.5, 0.5]))
    assert flow.shape == forward_kwargs['actions'].shape

@param('num_registers', (0, 4))
def test_register_tokens(num_registers):
    from mimic_video.mimic_video import MimicVideo

    model = MimicVideo(
        dim = 256,
        dim_video_hidden = 64,
        num_register_tokens = num_registers
    )

    actions = torch.randn(2, 32, 20)
    joint_state = torch.randn(2, 32)
    video_hiddens = torch.randn(2, 16, 64)

    loss = model(actions = actions, joint_state = joint_state, video_hiddens = video_hiddens)
    loss.backward()

    flow = model(actions = actions, joint_state = joint_state, video_hiddens = video_hiddens, time = torch.tensor([0.5, 0.5]))
    assert flow.shape == actions.shape

    sampled = model.sample(batch_size = 2, joint_state = joint_state, video_hiddens = video_hiddens)
    assert sampled.shape == (2, 32, 20)

@param('explore_candidates', (1, 4))
def test_explorative_modeling(explore_candidates):
    from mimic_video.mimic_video import MimicVideo

    model = MimicVideo(
        dim = 256,
        dim_video_hidden = 64,
        explore_candidates = explore_candidates,
        has_joint_latent_dynamics = True
    )

    batch_size = 2
    actions = torch.randn(batch_size, 32, 20)
    joint_state = torch.randn(batch_size, 32)
    video_hiddens = torch.randn(batch_size, 16, 64)
    next_joint_state_latent = torch.randn(batch_size, 256)

    loss = model(
        actions = actions,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        next_joint_state_latent = next_joint_state_latent
    )
    loss.backward()
    assert loss.numel() == 1

    loss_unreduced = model(
        actions = actions,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        next_joint_state_latent = next_joint_state_latent,
        return_unreduced_loss = True
    )
    assert loss_unreduced.shape == (batch_size,)

    loss_override = model(
        actions = actions,
        joint_state = joint_state,
        video_hiddens = video_hiddens,
        explore_candidates = 4
    )
    assert loss_override.numel() == 1

    sampled = model.sample(batch_size = batch_size, joint_state = joint_state, video_hiddens = video_hiddens)
    assert sampled.shape == (batch_size, 32, 20)

def test_minimax_h3_e2e():
    pytest.importorskip('diffusers.models.transformers.transformer_minimax_h3')

    from mimic_video.mimic_video import MimicVideo
    from mimic_video.minimax_h3_predict import MiniMaxH3PredictWrapper

    video_wrapper = MiniMaxH3PredictWrapper(
        extract_layer = 1,
        random_weights = True,
        tiny = True,
    )

    model = MimicVideo(256, video_wrapper, depth = 2)

    video = torch.rand(2, 5, 3, 16, 16) # 5 frames, 3 channels, 16 x 16

    joint_state = torch.randn(2, 32)

    actions = torch.randn(2, 32, 20)

    loss = model(
        prompts = [
            'put the package on the conveyer belt',
            'pass the butter'
        ],
        video = video,
        actions = actions,
        joint_state = joint_state
    )

    loss.backward()

    assert loss.numel() == 1

    # multi-layer extraction

    video_wrapper = MiniMaxH3PredictWrapper(
        extract_layers = [1, 2],
        random_weights = True,
        tiny = True,
    )

    model = MimicVideo(
        256,
        video_wrapper,
        depth = 2,
        extracted_video_layer_indices = [0, 1]
    )

    loss = model(
        prompts = 'put the package on the conveyer belt',
        video = video,
        actions = actions,
        joint_state = joint_state
    )

    loss.backward()

    assert loss.numel() == 1

    # audio conditioning - stereo waveform along with the video

    audio = torch.randn(2, 2, 8000)

    loss = model(
        prompts = 'put the package on the conveyer belt',
        video = video,
        audio = audio,
        actions = actions,
        joint_state = joint_state,
        context_frames = 2
    )

    loss.backward()

    assert loss.numel() == 1

    # inference sampling, which denoises the future latents with a flow ode solve

    pred_actions = model.sample(
        prompts = 'peel the orange',
        video = video[:1],
        audio = audio[:1],
        joint_state = joint_state[:1],
        steps = 2,
        context_frames = 2
    )

    assert pred_actions.shape == (1, 32, 20)

def test_minimax_h3_lora_e2e():
    pytest.importorskip('diffusers.models.transformers.transformer_minimax_h3')

    import os
    import shutil
    from torch.utils.data import Dataset
    from mimic_video.mimic_video import MimicVideo
    from mimic_video.minimax_h3_predict import MiniMaxH3PredictWrapper

    class DummyRobotDataset(Dataset):
        def __len__(self): return 1
        def __getitem__(self, _):
            return torch.rand(9, 3, 16, 16), torch.randn(2, 8000), torch.randint(0, 1000, (32,))

    save_path = './minimax-h3-lora-test'
    if os.path.exists(save_path):
        shutil.rmtree(save_path)

    # 1. setup video wrapper and finetune to get a lora, on audio-video pairs

    video_wrapper = MiniMaxH3PredictWrapper(
        extract_layers = [1, 2],
        random_weights = True,
        tiny = True
    )

    video_wrapper.finetune(
        DummyRobotDataset(),
        save_path = save_path,
        epochs = 1
    )

    # 2. instantiate new wrapper with the trained lora_path

    lora_wrapper = MiniMaxH3PredictWrapper(
        extract_layers = [1, 2],
        random_weights = True,
        tiny = True,
        lora_path = save_path
    )

    # 3. mimic video integration

    model = MimicVideo(
        dim = 256,
        video_predict_wrapper = lora_wrapper,
        depth = 2,
        extracted_video_layer_indices = [0, 1]
    )

    # 4. dummy states and actions

    video = torch.rand(1, 5, 3, 16, 16)
    joint_state = torch.randn(1, 32)
    actions = torch.randn(1, 32, 20)

    # 5. training forward pass

    loss = model(
        prompts = 'a task',
        video = video,
        actions = actions,
        joint_state = joint_state
    )

    loss.backward()
    assert loss.numel() == 1

    # 6. inference sampling

    sampled_actions = model.sample(
        prompts = 'the final task',
        video = video,
        joint_state = joint_state,
        steps = 2
    )

    assert sampled_actions.shape == (1, 32, 20)

    # cleanup

    if os.path.exists(save_path):
        shutil.rmtree(save_path)


def test_e2e_value_expert_and_qgf():
    from mimic_video import MimicVideo, CosmosPredictWrapper

    video_wrapper = CosmosPredictWrapper(
        extract_layer = 1,
        random_weights = True,
        tiny = True
    )

    model = MimicVideo(
        256,
        video_wrapper,
        depth = 2,
        has_value_expert = True
    )

    video = torch.rand(2, 5, 3, 16, 16)
    joint_state = torch.randn(2, 32)
    actions = torch.randn(2, 32, 20)
    returns = torch.tensor([0., -1.])

    prompts = [
        'put the package on the conveyer belt',
        'pass the butter'
    ]

    # joint flow + MoT value / q training with on-the-fly quantile conditioning

    loss = model(
        prompts = prompts,
        video = video,
        actions = actions,
        joint_state = joint_state,
        returns = returns
    )

    loss.backward()

    # value and q losses are independently optional

    v_only_loss = model(
        prompts = prompts,
        video = video,
        joint_state = joint_state,
        returns = returns,
        return_flow_loss = False,
        return_q_loss = False
    )

    v_only_loss.backward()

    q_only_loss = model(
        prompts = prompts,
        video = video,
        actions = actions,
        joint_state = joint_state,
        returns = returns,
        return_flow_loss = False,
        return_value_loss = False
    )

    q_only_loss.backward()

    # test-time Q-guided flow sampling

    sampled_actions = model.sample(
        prompts = 'peel the orange',
        video = video[:1],
        joint_state = joint_state[:1],
        steps = 2,
        advantage_quantiles = 0.9,
        qgf_scale = 0.05
    )

    assert sampled_actions.shape == (1, 32, 20)

def test_value_expert_and_qgf(monkeypatch):
    from mimic_video import MimicVideo

    torch.manual_seed(42)

    config = dict(
        dim = 32,
        dim_video_hidden = 16,
        action_chunk_len = 2,
        dim_action = 2,
        dim_joint_state = 4,
        depth = 2,
        dim_head = 8,
        heads = 4,
        attention_residual_heads = 2,
        attention_residual_dim_head = 8,
        proprio_mask_prob = 0.,
        advantage_dropout_prob = 0.2,
        model_output_clean = False,
        sample_time_fn = lambda t: 1. - torch.sqrt(0.999 - t)
    )

    model = MimicVideo(
        **config,
        has_value_expert = True,
        dim_value_expert = 24,
        value_expert_kwargs = dict(num_bins = 11)
    )

    plain = MimicVideo(**config, advantage_cond = True)
    plain.load_state_dict(model.state_dict(), strict = False)

    assert plain.value_expert is None

    video_hiddens = torch.randn(2, 6, 16)
    context_mask = torch.tensor([
        [True, True, True, True, True, True],
        [True, True, True, True, False, False]
    ])
    joint_state = torch.randn(2, 4)
    actions = torch.randn(2, 2, 2)
    other_actions = torch.randn(2, 2, 2) * 5. + 3.

    ctx = dict(
        video_hiddens = video_hiddens,
        context_mask = context_mask,
        joint_state = joint_state
    )

    # strict v / q segment mask isolation and action-flow parity

    model.eval()
    plain.eval()

    with torch.no_grad():
        v_only = model.forward_value_expert(**ctx)
        q_only = model.forward_value_expert(**ctx, actions = actions, compute_v = False)
        vq_1 = model.forward_value_expert(**ctx, actions = actions)
        vq_2 = model.forward_value_expert(**ctx, actions = other_actions)

        assert v_only.q is None and v_only.quantile is None
        assert q_only.v is None and q_only.quantile is None
        assert torch.allclose(v_only.v_logits, vq_1.v_logits, atol = 1e-5)
        assert torch.allclose(vq_1.v_logits, vq_2.v_logits, atol = 1e-5)
        assert torch.allclose(q_only.q_logits, vq_1.q_logits, atol = 1e-5)
        assert not torch.allclose(vq_1.q_logits, vq_2.q_logits, atol = 1e-4)

        shared = dict(
            **ctx,
            actions = actions,
            noise_latents = torch.randn_like(actions),
            advantage_quantiles = torch.tensor([0.2, 0.9]),
            return_intermediates = True
        )

        torch.manual_seed(7)
        _, inter_ve = model(**shared, returns = torch.tensor([-0.2, -0.8]))

        torch.manual_seed(7)
        _, inter_plain = plain(**shared)

        assert torch.allclose(inter_ve.losses.flow, inter_plain.losses.flow, atol = 1e-5)

        # value expert without advantage conditioning matches plain MimicVideo identically

        base = MimicVideo(**config).eval()
        ve_only = MimicVideo(**config, has_value_expert = True, advantage_cond = False, dim_value_expert = 24, value_expert_kwargs = dict(num_bins = 11)).eval()
        ve_only.load_state_dict(base.state_dict(), strict = False)

        noise_eval = torch.randn_like(actions)
        assert torch.allclose(
            base.sample(**ctx, steps = 3, noise_latents = noise_eval, disable_progress_bar = True),
            ve_only.sample(**ctx, steps = 3, noise_latents = noise_eval, disable_progress_bar = True),
            atol = 1e-6
        )

    # strict one-way gradient isolation:
    # state & action tokens never attend to v or q; v never sees actions or q; q never sees v

    model.train()

    captured = {}
    hook = model.value_expert.final_norm.register_forward_hook(lambda _m, _i, out: captured.update(tokens = out))

    actions_req = actions.clone().requires_grad_()
    out = model.forward_value_expert(**ctx, actions = actions_req)
    hook.remove()

    state_and_action_embeds = captured['tokens'][:, :-2]
    vq_params = (model.value_expert.v_token, model.value_expert.q_token)

    sa_grads = torch.autograd.grad(state_and_action_embeds.square().sum(), vq_params, allow_unused = True, retain_graph = True)
    v_grads = torch.autograd.grad(out.v_logits.square().sum(), (actions_req, model.value_expert.q_token), allow_unused = True, retain_graph = True)
    q_grads = torch.autograd.grad(out.q_logits.square().sum(), (actions_req, model.value_expert.v_token), allow_unused = True)

    assert all(g is None or g.abs().max() == 0. for g in (*sa_grads, *v_grads, q_grads[1]))
    assert q_grads[0].abs().sum() > 0.

    # value expert is skipped when unused and stays frozen for on-the-fly quantiles

    def fail_if_called(*_, **__):
        raise AssertionError('value expert should not run')

    with monkeypatch.context() as m:
        m.setattr(model.value_expert, 'forward', fail_if_called)

        model(**ctx, actions = actions, advantage_quantiles = 0.5)
        model.sample(**ctx, steps = 2, advantage_quantiles = 0.9, cond_scale = 1.5, disable_progress_bar = True)

    model.zero_grad()

    loss = model(**ctx, actions = actions)
    loss.backward()

    assert all(p.grad is None for p in model.value_expert.parameters())

    # bimodal training verifying learned Q > V, quantile steering, and QGF

    optim = torch.optim.AdamW(model.parameters(), lr = 5e-3)

    batch_size = 16
    half = batch_size // 2

    train_vh = video_hiddens[:1].expand(batch_size, -1, -1)
    train_js = joint_state[:1].expand(batch_size, -1)

    train_actions = torch.cat((
        torch.ones((half, 2, 2)),
        -torch.ones((half, 2, 2))
    ))

    train_returns = torch.cat((
        torch.zeros(half),
        -torch.ones(half)
    ))

    for _ in range(250):
        optim.zero_grad()

        loss = model(
            video_hiddens = train_vh,
            joint_state = train_js,
            actions = train_actions,
            returns = train_returns,
            knowledge_insulate = True
        )

        loss.backward()
        optim.step()

    model.eval()

    with torch.no_grad():
        eval_actions = torch.cat((
            torch.ones((1, 2, 2)),
            -torch.ones((1, 2, 2))
        ))

        val = model.forward_value_expert(
            video_hiddens = train_vh[:2],
            joint_state = train_js[:2],
            actions = eval_actions
        )

        assert val.q[0] > val.v[0] > val.q[1]
        assert val.quantile[0] > 0.85
        assert val.quantile[1] < 0.6

        torch.manual_seed(99)
        noise = torch.randn(batch_size, 2, 2)

        sample_kwargs = dict(
            video_hiddens = train_vh,
            joint_state = train_js,
            steps = 6,
            noise_latents = noise,
            disable_progress_bar = True
        )

        bc = model.sample(**sample_kwargs, advantage_quantiles = 0.0)
        opt = model.sample(**sample_kwargs, advantage_quantiles = 0.9)
        qgf = model.sample(**sample_kwargs, advantage_quantiles = 0.0, qgf_scale = 5.)

        q_bc = model.forward_value_expert(video_hiddens = train_vh, joint_state = train_js, actions = bc).q.mean()
        q_qgf = model.forward_value_expert(video_hiddens = train_vh, joint_state = train_js, actions = qgf).q.mean()

        assert opt.mean() > bc.mean() + 0.3
        assert opt.mean() > 0.5
        assert qgf.mean() > bc.mean()
        assert q_qgf > q_bc
