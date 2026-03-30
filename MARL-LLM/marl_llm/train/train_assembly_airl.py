import torch
import time
import os
import random
import numpy as np
import gym
from gym.wrappers import AssemblySwarmWrapper
from cfg.assembly_cfg import gpsargs as args
from pathlib import Path
from tensorboardX import SummaryWriter
from datetime import datetime
from algorithm.utils import ReplayBufferAgent, ReplayBufferExpert
from algorithm.algorithms import AIRL, MADDPG
from collections import deque


class MetricsTracker:
    """Track training metrics for monitoring convergence and performance."""
    
    def __init__(self, window_size=100):
        self.reward_window = deque(maxlen=window_size)
        self.convergence_values = []
        self.discriminator_losses = []
    
    def update_reward(self, reward):
        """Update reward window for convergence tracking."""
        self.reward_window.append(reward)
    
    def get_convergence_rate(self):
        """Calculate convergence rate using exponential moving average."""
        if len(self.reward_window) < 2:
            return 0.0
        rewards = list(self.reward_window)
        ema_short = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
        ema_long = np.mean(rewards[-50:]) if len(rewards) >= 50 else np.mean(rewards)
        convergence_rate = (ema_short - ema_long) / (abs(ema_long) + 1e-6)
        return convergence_rate
    
    def get_mean_reward(self):
        """Get mean reward from window."""
        return np.mean(self.reward_window) if len(self.reward_window) > 0 else 0.0
    
    def get_reward_uniformity(self):
        """Get uniformity of rewards (1.0 - std/mean ratio)."""
        if len(self.reward_window) < 1:
            return 0.0
        rewards = list(self.reward_window)
        mean_rew = np.mean(rewards)
        std_rew = np.std(rewards)
        if abs(mean_rew) < 1e-6:
            return 1.0
        uniformity = 1.0 / (1.0 + std_rew / (abs(mean_rew) + 1e-6))
        return uniformity


def run(cfg):
    """
    Main training function for AIRL (Adversarial Inverse Reinforcement Learning) with MADDPG.
    This function implements the complete AIRL training pipeline:
    1. Loads expert demonstrations
    2. Trains a discriminator to distinguish expert vs policy actions
    3. Uses discriminator rewards to train MADDPG agents
    4. Alternates between discriminator and policy updates
    
    Args:
        cfg: Configuration object containing training parameters.
    """
    ## ======================================= Setup Logging =======================================
    # Create timestamped directories for model saving and logging
    model_dir = './' / Path('./models') / cfg.env_name 
    curr_run = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = model_dir / curr_run   
    log_dir = run_dir / 'logs'    
    os.makedirs(log_dir)    
    logger = SummaryWriter(str(log_dir))  # TensorBoard logging

    ## ======================================= Initialize =======================================
    # Set random seeds for reproducible training
    torch.manual_seed(cfg.seed)  
    np.random.seed(cfg.seed) 
    random.seed(cfg.seed)  
    
    # Configure PyTorch based on device
    if cfg.device == 'cpu':
        torch.set_num_threads(cfg.n_training_threads) 
    elif cfg.device == 'gpu':
        torch.cuda.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

    # Initialize assembly swarm environment
    scenario_name = 'AssemblySwarm-v0'
    base_env = gym.make(scenario_name).unwrapped
    env = AssemblySwarmWrapper(base_env, args)
    start_stop_num = [slice(0, env.num_agents)]  # Multi-agent indexing

    ## ======================================= Setup Buffers =======================================
    # Load expert demonstration data
    model_dir = './' / Path('./eval') / 'expert_data' 
    curr_run = 'your_run_name'  # Replace with actual expert data run name, e.g., '2025-01-19-11-48-15'
    expert_dir = os.path.join(model_dir, curr_run, 'expert_data.npz') 
    
    # Initialize expert buffer and load demonstration data
    expert_buffer = ReplayBufferExpert(
        cfg.buffer_length, env.num_agents, 
        state_dim=env.observation_space.shape[0], 
        action_dim=env.action_space.shape[0], 
        start_stop_index=start_stop_num[0]
    )
    expert_buffer.load(expert_dir)
    expert_buffer.total_length = expert_buffer.obs_buffs.shape[0]
    
    # Initialize agent experience buffer for policy learning
    agent_buffer = [ReplayBufferAgent(
        cfg.buffer_length, env.num_agents, 
        state_dim=env.observation_space.shape[0], 
        action_dim=env.action_space.shape[0], 
        start_stop_index=start_stop_num[0]
    )]    
    
    ## ======================================= Initialize Algorithms =======================================
    # Initialize MADDPG
    adversary_alg = None
    maddpg = MADDPG.init_from_env(
        env, agent_alg=cfg.agent_alg, adversary_alg=adversary_alg, 
        tau=cfg.tau, lr_actor=cfg.lr_actor, lr_critic=cfg.lr_critic, 
        hidden_dim=cfg.hidden_dim, device=cfg.device, 
        epsilon=cfg.epsilon, noise=cfg.noise_scale, name=cfg.env_name
    )
    
    # Option to load pre-trained MADDPG model
    # last_run = '2024-10-12-19-25-13'
    # last_run_dir = model_dir / last_run / 'model.pt'
    # maddpg = MADDPG.init_from_save(last_run_dir)

    # Initialize AIRL discriminator
    airl = AIRL(
        state_dim=env.observation_space.shape[0], 
        action_dim=env.action_space.shape[0], 
        hidden_dim=cfg.hidden_dim, hidden_num=cfg.hidden_num, 
        lr_discriminator=cfg.lr_discriminator, 
        expert_buffer=expert_buffer, device=cfg.device
    )

    torch_agent_actions = []  # Store agent actions for training

    ## ======================================= Training Loop =======================================
    print('AIRL training starts...')
    
    # Initialize metrics tracker
    metrics = MetricsTracker(window_size=100)
    
    # Storage for losses and timing details
    step_times = {'env': [], 'policy': [], 'discriminator': [], 'policy_update': []}
    
    for ep_index in range(0, cfg.n_episodes, cfg.n_rollout_threads):
        # Initialize episode metrics
        episode_reward_mean_bar = 0
        episode_reward_std_bar = 0
        obs = env.reset()  
        start_stop_num = [slice(0, env.n_a)]    
        episode_actions = []  # Track actions for uniformity
        
        # Prepare MADDPG for data collection
        maddpg.prep_rollouts(device='cpu') 
        maddpg.scale_noise(maddpg.noise, maddpg.epsilon)  # Apply exploration noise
        maddpg.reset_noise()

        # Apply learning rate decay to discriminator if enabled
        if cfg.disc_use_linear_lr_decay:
            airl.lr_decay(ep_index, cfg.n_episodes)
        
        ########################### Episode Rollout ###########################
        start_time_1 = time.time()
        policy_time = 0
        env_step_time = 0
        
        for et_index in range(cfg.episode_length):
            # Render environment periodically for visualization
            if ep_index % 500 == 0:
                env.render()

            # Get actions from MADDPG policy with exploration (track policy execution time)
            policy_start = time.time()
            torch_obs = torch.Tensor(obs).requires_grad_(False)  
            torch_agent_actions, torch_log_pis = maddpg.step(torch_obs, start_stop_num, explore=True) 
            policy_time += time.time() - policy_start
            
            agent_actions = np.column_stack([ac.data.numpy() for ac in torch_agent_actions])
            log_pis = np.column_stack([log_pi.data.numpy() for log_pi in torch_log_pis])
            episode_actions.append(agent_actions.flatten())

            # Execute actions in environment
            env_start = time.time()
            next_obs, rewards, dones, _, _ = env.step(agent_actions)
            env_step_time += time.time() - env_start

            # Store transition in agent buffer (includes log probabilities for AIRL)
            agent_buffer[0].push(obs, agent_actions, rewards, next_obs, dones, 
                               start_stop_num[0], log_pi_orig=log_pis)
            obs = next_obs  

            # Accumulate episode rewards for logging
            episode_reward_mean_bar += np.mean(rewards)  # Sparse environment rewards
            episode_reward_std_bar += np.std(rewards)    # Reward variance

        end_time_1 = time.time()
        step_times['env'].append(env_step_time)
        step_times['policy'].append(policy_time)
        
        ########################### Training Updates ###########################
        start_time_2 = time.time()
        maddpg.prep_training(device=cfg.device)
        
        disc_losses = {'discriminator': [], 'loss_pi': [], 'loss_exp': [], 'acc_pi': [], 'acc_exp': []}
        policy_losses = {'vf_loss': [], 'pol_loss': [], 'reg_loss': []}
        
        # Train discriminator every 3 episodes
        if ep_index % 3 == 0:
            disc_start = time.time()
            for _ in range(20):  # Multiple discriminator updates per training step
                for a_i in range(maddpg.nagents):
                    # Sample agent experiences
                    sample = agent_buffer[a_i].sample(cfg.batch_size, 
                                                    to_gpu=True if cfg.device == 'gpu' else False, 
                                                    is_log_pi=True)
                    obs_sample, acs_sample, _, next_obs_sample, dones_sample, _, log_pis_sample = sample

                    # Update AIRL discriminator to distinguish expert vs policy actions
                    disc_loss_data = airl.update(obs_sample, acs_sample, log_pis_sample, 
                              next_obs_sample, dones_sample, logger=logger, return_losses=True)
                    if disc_loss_data:
                        disc_losses['discriminator'].append(disc_loss_data.get('discriminator_loss', 0))
                        disc_losses['loss_pi'].append(disc_loss_data.get('loss_pi', 0))
                        disc_losses['loss_exp'].append(disc_loss_data.get('loss_exp', 0))
                        disc_losses['acc_pi'].append(disc_loss_data.get('acc_pi', 0))
                        disc_losses['acc_exp'].append(disc_loss_data.get('acc_exp', 0))
            step_times['discriminator'].append(time.time() - disc_start)

        # Train MADDPG policy using discriminator rewards
        policy_start = time.time()
        for _ in range(20):  # Multiple policy updates per training step
            for a_i in range(maddpg.nagents):
                if len(agent_buffer[a_i]) >= cfg.batch_size:
                    # Sample agent experiences
                    sample = agent_buffer[a_i].sample(cfg.batch_size, 
                                                    to_gpu=True if cfg.device == 'gpu' else False, 
                                                    is_log_pi=True)  
                    obs_sample, acs_sample, _, next_obs_sample, dones_sample, _, log_pis_sample = sample

                    # Calculate rewards using AIRL discriminator (replaces environment rewards)
                    rew_sample = airl.discriminator.calculate_reward(obs_sample, acs_sample, 
                                                                   log_pis_sample, next_obs_sample, dones_sample)

                    # Update MADDPG policy with discriminator rewards
                    policy_loss_data = maddpg.update(obs_sample, acs_sample, rew_sample, next_obs_sample, 
                                dones_sample, a_i, logger=logger, return_losses=True)
                    if policy_loss_data:
                        policy_losses['vf_loss'].append(policy_loss_data.get('vf_loss', 0))
                        policy_losses['pol_loss'].append(policy_loss_data.get('pol_loss', 0))
                        policy_losses['reg_loss'].append(policy_loss_data.get('reg_loss', 0))
            
            # Update target networks for stable learning
            maddpg.update_all_targets()
        step_times['policy_update'].append(time.time() - policy_start)
            
        # Switch back to rollout mode
        maddpg.prep_rollouts(device='cpu')  

        # Decay exploration noise over training
        maddpg.noise = max(0.4, maddpg.noise - cfg.noise_scale/cfg.n_episodes)
        # Optional: decay epsilon-greedy exploration
        # maddpg.epsilon = max(0.1, maddpg.epsilon - cfg.epsilon/cfg.n_episodes)
        
        end_time_2 = time.time()

        
        ########################### Logging and Saving ###########################
        # Update metrics tracker
        mean_reward = episode_reward_mean_bar / cfg.episode_length
        rewards_uniformity = episode_reward_std_bar / cfg.episode_length
        metrics.update_reward(mean_reward)
        
        # Calculate action uniformity (entropy-based measure)
        if episode_actions:
            episode_actions_arr = np.array(episode_actions)
            action_std = np.std(episode_actions_arr, axis=0)
            action_mean = np.mean(np.abs(episode_actions_arr), axis=0)
            action_uniformity = 1.0 / (1.0 + np.mean(action_std / (action_mean + 1e-6)))
        else:
            action_uniformity = 0.0
        
        convergence_rate = metrics.get_convergence_rate()
        reward_uniformity = metrics.get_reward_uniformity()
        
        # Average losses from training
        avg_disc_loss = np.mean(disc_losses['discriminator']) if disc_losses['discriminator'] else 0.0
        avg_loss_pi = np.mean(disc_losses['loss_pi']) if disc_losses['loss_pi'] else 0.0
        avg_loss_exp = np.mean(disc_losses['loss_exp']) if disc_losses['loss_exp'] else 0.0
        avg_acc_pi = np.mean(disc_losses['acc_pi']) if disc_losses['acc_pi'] else 0.0
        avg_acc_exp = np.mean(disc_losses['acc_exp']) if disc_losses['acc_exp'] else 0.0
        
        avg_vf_loss = np.mean(policy_losses['vf_loss']) if policy_losses['vf_loss'] else 0.0
        avg_pol_loss = np.mean(policy_losses['pol_loss']) if policy_losses['pol_loss'] else 0.0
        avg_reg_loss = np.mean(policy_losses['reg_loss']) if policy_losses['reg_loss'] else 0.0
        
        # Calculate environment-specific metrics
        try:
            coverage = env.coverage_rate()
            dist_uniformity = env.distribution_uniformity()
            voronoi_uniformity = env.voronoi_based_uniformity()
        except Exception as e:
            coverage = 0.0
            dist_uniformity = 0.0
            voronoi_uniformity = 0.0
        
        # Print training progress
        if ep_index % 10 == 0:
            rollout_time = end_time_1 - start_time_1
            training_time = end_time_2 - start_time_2
            
            print(f"\n{'='*120}")
            print(f"Episode {ep_index:5d}/{cfg.n_episodes:5d} | Agents: {env.n_a}")
            print(f"{'='*120}")
            print(f"REWARDS:              Mean: {mean_reward:8.4f} | Std: {rewards_uniformity:8.4f} | Uniformity: {reward_uniformity:6.3f}")
            print(f"CONVERGENCE:          Rate: {convergence_rate:8.4f}")
            print(f"ACTIONS:              Uniformity: {action_uniformity:6.3f}")
            print(f"ENVIRONMENT METRICS:  Coverage: {coverage:6.3f} | Dist Uniformity: {dist_uniformity:6.3f} | Voronoi Uniformity: {voronoi_uniformity:6.3f}")
            print(f"DISCRIMINATOR LOSSES: Total: {avg_disc_loss:8.4f} | Loss_Pi: {avg_loss_pi:8.4f} | Loss_Exp: {avg_loss_exp:8.4f}")
            print(f"DISCRIMINATOR ACC:    Policy (Fake): {avg_acc_pi:6.3f} | Expert (Real): {avg_acc_exp:6.3f}")
            print(f"POLICY LOSSES:        VF: {avg_vf_loss:8.4f} | Policy: {avg_pol_loss:8.4f} | Reg: {avg_reg_loss:8.4f}")
            disc_time = step_times['discriminator'][-1] if step_times['discriminator'] else 0
            pol_update_time = step_times['policy_update'][-1] if step_times['policy_update'] else 0
            print(f"TIMING (sec):         Rollout: {rollout_time:6.2f} | Policy Exec: {step_times['policy'][-1] if step_times['policy'] else 0:6.2f} | Env Step: {step_times['env'][-1] if step_times['env'] else 0:6.2f}")
            print(f"     (cont.)          Disc Update: {disc_time:6.2f} | Policy Update: {pol_update_time:6.2f} | Total Training: {training_time:6.2f}")
            print(f"{'='*120}\n")
            
        # Log metrics to TensorBoard
        if ep_index % cfg.save_interval == 0:
            logger.add_scalars('agent/rewards', {
                'mean': mean_reward,
                'std': rewards_uniformity,
                'uniformity': reward_uniformity
            }, ep_index)
            
            logger.add_scalars('agent/convergence', {
                'convergence_rate': convergence_rate
            }, ep_index)
            
            logger.add_scalars('agent/uniformities', {
                'action_uniformity': action_uniformity,
                'reward_uniformity': reward_uniformity
            }, ep_index)
            
            logger.add_scalars('environment/metrics', {
                'coverage_rate': coverage,
                'distribution_uniformity': dist_uniformity,
                'voronoi_uniformity': voronoi_uniformity
            }, ep_index)
            
            logger.add_scalars('agent/discriminator_losses', {
                'total': avg_disc_loss,
                'loss_pi': avg_loss_pi,
                'loss_exp': avg_loss_exp
            }, ep_index)
            
            logger.add_scalars('agent/discriminator_accuracy', {
                'policy_fake_acc': avg_acc_pi,
                'expert_real_acc': avg_acc_exp
            }, ep_index)
            
            logger.add_scalars('agent/policy_losses', {
                'vf_loss': avg_vf_loss,
                'policy_loss': avg_pol_loss,
                'regularization_loss': avg_reg_loss
            }, ep_index)
            
            logger.add_scalars('timing/seconds', {
                'rollout': rollout_time,
                'policy_execution': step_times['policy'][-1] if step_times['policy'] else 0,
                'env_step': step_times['env'][-1] if step_times['env'] else 0,
                'discriminator_update': disc_time,
                'policy_update': pol_update_time,
                'total_training': training_time
            }, ep_index)

        # Save incremental model checkpoints
        if ep_index % (4 * cfg.save_interval) < cfg.n_rollout_threads:   
            os.makedirs(run_dir / 'incremental', exist_ok=True)
            maddpg.save(run_dir / 'incremental' / ('model_ep%i.pt' % (ep_index + 1)))

    ## ======================================= Final Saving =======================================
    # Save final trained models
    maddpg.save(run_dir / 'model.pt')          # Save MADDPG policy
    airl.save(run_dir / 'discriminator.pt')    # Save AIRL discriminator
    
    # Export training logs and close logger
    logger.export_scalars_to_json(str(log_dir / 'summary.json'))
    logger.close()
    
    print("AIRL training completed successfully!")
    print(f"Models saved to: {run_dir}")
    
if __name__ == '__main__':
    run(args)