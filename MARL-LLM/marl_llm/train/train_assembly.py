import torch
import time
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
from datetime import datetime
import gym
from gym.wrappers import AssemblySwarmWrapper
from cfg.assembly_cfg import gpsargs as args
from pathlib import Path
from algorithm.utils import ReplayBufferAgent
from algorithm.algorithms import MADDPG
from collections import deque


class MetricsTracker:
    """Track training metrics for monitoring convergence and performance."""
    
    def __init__(self, window_size=100):
        self.reward_window = deque(maxlen=window_size)
        self.convergence_values = []
        self.actor_losses = []
        self.critic_losses = []
    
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
    Main training function for MADDPG.
    
    Args:
        cfg: Configuration object containing training hyperparameters and settings
    """
    
    ## ======================================= Setup Logging =======================================
    # Create directories for model saving and logging
    model_dir = './' / Path('./models') / cfg.env_name 
    curr_run = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = model_dir / curr_run   
    log_dir = run_dir / 'logs'    
    os.makedirs(log_dir)    
    logger = SummaryWriter(str(log_dir))  

    ## ======================================= Initialize Environment =======================================
    # Set random seeds for reproducibility
    torch.manual_seed(cfg.seed)  
    np.random.seed(cfg.seed) 
    random.seed(cfg.seed)  
    
    # Configure device-specific settings
    if cfg.device == 'cpu':
        torch.set_num_threads(cfg.n_training_threads) 
    elif cfg.device == 'gpu':
        torch.cuda.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

    # Initialize environment
    scenario_name = 'AssemblySwarm-v0'
    base_env = gym.make(scenario_name).unwrapped
    env = AssemblySwarmWrapper(base_env, args)
    start_stop_num = [slice(0, env.num_agents)]  # Agent indexing for multi-agent setup

    # Initialize MADDPG algorithm
    adversary_alg = None  # No adversarial agents in this setup
    maddpg = MADDPG.init_from_env(env, agent_alg=cfg.agent_alg, adversary_alg=adversary_alg, 
                                  tau=cfg.tau, lr_actor=cfg.lr_actor, lr_critic=cfg.lr_critic, 
                                  hidden_dim=cfg.hidden_dim, device=cfg.device, epsilon=cfg.epsilon, 
                                  noise=cfg.noise_scale, name=cfg.env_name)
    
    # Option to load from previous checkpoint (currently commented out)
    # last_run = '2025-01-08-19-57-46'
    # last_run_dir = model_dir / last_run / 'model.pt'
    # maddpg = MADDPG.init_from_save(last_run_dir)

    # Initialize replay buffer for experience storage
    agent_buffer = [ReplayBufferAgent(cfg.buffer_length, env.num_agents, 
                                     state_dim=env.observation_space.shape[0], 
                                     action_dim=env.action_space.shape[0], 
                                     start_stop_index=start_stop_num[0])]  

    torch_agent_actions = []  # Container for agent actions
    
    # Initialize metrics tracker
    metrics = MetricsTracker(window_size=100)
    
    # Storage for losses and timing details
    episode_losses = {'vf_loss': [], 'pol_loss': [], 'reg_loss': []}
    step_times = {'env': [], 'policy': [], 'update': []}

    ## ======================================= Training Loop =======================================
    print('Training Starts...')
    for ep_index in range(0, cfg.n_episodes, cfg.n_rollout_threads):
        # Initialize episode metrics
        episode_reward_mean_bar = 0
        episode_reward_std_bar = 0
        episode_actions = []  # Track actions for uniformity
        
        # Reset environment and prepare for rollout
        obs = env.reset()  
        start_stop_num = [slice(0, env.n_a)]    
        maddpg.prep_rollouts(device='cpu')  # Set networks to CPU for environment interaction
      
        # Configure exploration noise
        maddpg.scale_noise(maddpg.noise, maddpg.epsilon)
        maddpg.reset_noise()
        
        ########################### Episode Rollout ###########################
        start_time_1 = time.time()
        policy_time = 0
        env_step_time = 0
        
        for et_index in range(cfg.episode_length):
            # Render environment periodically for visualization
            if ep_index % 500 == 0:
                env.render()

            # Get actions from MADDPG agents (track policy execution time)
            policy_start = time.time()
            torch_obs = torch.Tensor(obs).requires_grad_(False)  
            torch_agent_actions, _ = maddpg.step(torch_obs, start_stop_num, explore=True) 
            policy_time += time.time() - policy_start
            
            agent_actions = np.column_stack([ac.data.numpy() for ac in torch_agent_actions])
            episode_actions.append(agent_actions.flatten())

            # Execute actions in environment
            env_start = time.time()
            next_obs, rewards, dones, _, agent_actions_prior = env.step(agent_actions)
            env_step_time += time.time() - env_start

            # Store experience in replay buffer
            agent_buffer[0].push(obs, agent_actions, rewards, next_obs, dones, 
                               start_stop_num[0], agent_actions_prior)
            obs = next_obs  

            # Accumulate reward statistics
            episode_reward_mean_bar += np.mean(rewards)  # Mean reward across agents
            episode_reward_std_bar += np.std(rewards)    # Reward variance across agents

        end_time_1 = time.time()
        step_times['env'].append(env_step_time)
        step_times['policy'].append(policy_time)
        ########################### Training Phase ###########################
        start_time_2 = time.time()
        maddpg.prep_training(device=cfg.device)  # Move networks to training device
        
        batch_losses = {'vf_loss': [], 'pol_loss': [], 'reg_loss': []}
        
        # Perform multiple training updates per episode
        for _ in range(20):      
            for a_i in range(maddpg.nagents):
                # Check if buffer has enough samples for training
                if len(agent_buffer[a_i]) >= cfg.batch_size:
                    # Sample batch from replay buffer
                    sample = agent_buffer[a_i].sample(cfg.batch_size, 
                                                    to_gpu=True if cfg.device == 'gpu' else False, 
                                                    is_prior=True if cfg.training_method == 'llm_rl' else False)  
                    obs_sample, acs_sample, rews_sample, next_obs_sample, dones_sample, acs_prior_sample, _ = sample
                    
                    # Update MADDPG networks and capture losses
                    loss_data = maddpg.update(obs_sample, acs_sample, rews_sample, next_obs_sample, dones_sample, 
                                a_i, acs_prior_sample, env.alpha, logger=logger, return_losses=True)
                    if loss_data:
                        batch_losses['vf_loss'].append(loss_data.get('vf_loss', 0))
                        batch_losses['pol_loss'].append(loss_data.get('pol_loss', 0))
                        batch_losses['reg_loss'].append(loss_data.get('reg_loss', 0))
            
            # Update target networks
            maddpg.update_all_targets()
            
        maddpg.prep_rollouts(device='cpu')   # Return to CPU for next rollout

        # Decay exploration parameters
        maddpg.noise = max(0.5, maddpg.noise - cfg.noise_scale/cfg.n_episodes)
        # maddpg.epsilon = max(0.1, maddpg.epsilon - cfg.epsilon/cfg.n_episodes)  # Optional epsilon decay

        # Update regularization coefficient for prior actions
        env.env.alpha = 0.1
        end_time_2 = time.time()
        step_times['update'].append(end_time_2 - start_time_2)

        ########################### Logging and Checkpointing ###########################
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
        
        # Calculate environment-specific metrics
        try:
            coverage = env.coverage_rate()
            dist_uniformity = env.distribution_uniformity()
            voronoi_uniformity = env.voronoi_based_uniformity()
        except Exception as e:
            coverage = 0.0
            dist_uniformity = 0.0
            voronoi_uniformity = 0.0
        
        convergence_rate = metrics.get_convergence_rate()
        reward_uniformity = metrics.get_reward_uniformity()
        
        # Average losses from batch
        avg_vf_loss = np.mean(batch_losses['vf_loss']) if batch_losses['vf_loss'] else 0.0
        avg_pol_loss = np.mean(batch_losses['pol_loss']) if batch_losses['pol_loss'] else 0.0
        avg_reg_loss = np.mean(batch_losses['reg_loss']) if batch_losses['reg_loss'] else 0.0
        
        # Print training progress
        if ep_index % 10 == 0:
            rollout_time = end_time_1 - start_time_1
            training_time = end_time_2 - start_time_2
            
            print(f"\n{'='*100}")
            print(f"Episode {ep_index:5d}/{cfg.n_episodes:5d} | Agents: {env.n_a}")
            print(f"{'='*100}")
            print(f"REWARDS:            Mean: {mean_reward:8.4f} | Std: {rewards_uniformity:8.4f} | Uniformity: {reward_uniformity:6.3f}")
            print(f"CONVERGENCE:        Rate: {convergence_rate:8.4f}")
            print(f"ACTIONS:            Uniformity: {action_uniformity:6.3f}")
            print(f"ENVIRONMENT METRICS:")
            print(f"  - Coverage Rate: {coverage:6.3f} | Dist Uniformity: {dist_uniformity:6.3f} | Voronoi Uniformity: {voronoi_uniformity:6.3f}")
            print(f"LOSSES:             VF: {avg_vf_loss:8.4f} | Policy: {avg_pol_loss:8.4f} | Reg: {avg_reg_loss:8.4f}")
            print(f"TIMING (sec):       Rollout: {rollout_time:6.2f} | Policy Exec: {step_times['policy'][-1] if step_times['policy'] else 0:6.2f} | Env Step: {step_times['env'][-1] if step_times['env'] else 0:6.2f} | Training: {training_time:6.2f}")
            print(f"{'='*100}\n")
            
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
            
            logger.add_scalars('agent/losses', {
                'vf_loss': avg_vf_loss,
                'policy_loss': avg_pol_loss,
                'regularization_loss': avg_reg_loss
            }, ep_index)
            
            logger.add_scalars('timing/seconds', {
                'rollout': end_time_1 - start_time_1,
                'policy_execution': step_times['policy'][-1] if step_times['policy'] else 0,
                'env_step': step_times['env'][-1] if step_times['env'] else 0,
                'training': end_time_2 - start_time_2
            }, ep_index)

        # Save incremental model checkpoints
        if ep_index % (4 * cfg.save_interval) < cfg.n_rollout_threads:   
            os.makedirs(run_dir / 'incremental', exist_ok=True)
            maddpg.save(run_dir / 'incremental' / ('model_ep%i.pt' % (ep_index + 1)))

    # Save final trained model
    maddpg.prep_training(device=cfg.device)
    maddpg.save(run_dir / 'model.pt')

    ## ======================================= Evaluation Phase =======================================
    print('\n' + '='*100)
    print('EVALUATION PHASE STARTING')
    print('='*100)
    print(f'Running 3 evaluation episodes per shape (no offsets, no rotation)')
    print(f'Number of shapes to evaluate: {env.num_train_shape}')
    print('='*100 + '\n')
    
    maddpg.prep_rollouts(device='cpu')
    num_eval_episodes_per_shape = 3
    
    # Storage for evaluation results per shape
    eval_results = {}
    
    for shape_idx in range(env.num_train_shape):
        shape_metrics = {
            'rewards': [],
            'coverage': [],
            'dist_uniformity': [],
            'voronoi_uniformity': []
        }
        
        print(f"\n{'='*80}")
        print(f"Evaluating Shape {shape_idx}")
        print(f"{'='*80}")
        
        for eval_ep in range(num_eval_episodes_per_shape):
            # Reset environment for this specific shape (no offsets/rotation)
            obs = env.reset_eval(shape_idx)
            episode_reward = 0
            
            for step in range(cfg.episode_length):
                # Render evaluation episodes
                env.render()
                
                # Get actions without exploration noise
                torch_obs = torch.Tensor(obs).requires_grad_(False)
                torch_agent_actions, _ = maddpg.step(torch_obs, start_stop_num, explore=False)
                agent_actions = np.column_stack([ac.data.numpy() for ac in torch_agent_actions])
                
                # Execute actions
                next_obs, rewards, dones, _, _ = env.step(agent_actions)
                obs = next_obs
                episode_reward += np.mean(rewards)
            
            # Compute final metrics for this episode
            try:
                coverage = env.coverage_rate()
                dist_uniformity = env.distribution_uniformity()
                voronoi_uniformity = env.voronoi_based_uniformity()
            except Exception:
                coverage = 0.0
                dist_uniformity = 0.0
                voronoi_uniformity = 0.0
            
            mean_reward = episode_reward / cfg.episode_length
            
            # Store metrics
            shape_metrics['rewards'].append(mean_reward)
            shape_metrics['coverage'].append(coverage)
            shape_metrics['dist_uniformity'].append(dist_uniformity)
            shape_metrics['voronoi_uniformity'].append(voronoi_uniformity)
            
            print(f"  Episode {eval_ep + 1}/{num_eval_episodes_per_shape}: "
                  f"Reward={mean_reward:.4f}, Coverage={coverage:.3f}, "
                  f"Dist Uniformity={dist_uniformity:.3f}, Voronoi={voronoi_uniformity:.3f}")
        
        # Average results for this shape
        avg_reward = np.mean(shape_metrics['rewards'])
        avg_coverage = np.mean(shape_metrics['coverage'])
        avg_dist_uniformity = np.mean(shape_metrics['dist_uniformity'])
        avg_voronoi_uniformity = np.mean(shape_metrics['voronoi_uniformity'])
        
        eval_results[shape_idx] = {
            'avg_reward': avg_reward,
            'avg_coverage': avg_coverage,
            'avg_dist_uniformity': avg_dist_uniformity,
            'avg_voronoi_uniformity': avg_voronoi_uniformity,
            'all_episodes': shape_metrics
        }
        
        print(f"\n  --- Shape {shape_idx} Average (over {num_eval_episodes_per_shape} episodes) ---")
        print(f"  Reward:            {avg_reward:.4f}")
        print(f"  Coverage:          {avg_coverage:.3f}")
        print(f"  Dist Uniformity:   {avg_dist_uniformity:.3f}")
        print(f"  Voronoi:           {avg_voronoi_uniformity:.3f}")
    
    # Print overall evaluation summary
    print('\n' + '='*100)
    print('EVALUATION SUMMARY')
    print('='*100)
    print(f"{'Shape':<10} {'Avg Reward':<15} {'Avg Coverage':<15} {'Avg Dist Unif':<15} {'Avg Voronoi':<15}")
    print('-'*70)
    for shape_idx, results in eval_results.items():
        print(f"{shape_idx:<10} {results['avg_reward']:<15.4f} {results['avg_coverage']:<15.3f} "
              f"{results['avg_dist_uniformity']:<15.3f} {results['avg_voronoi_uniformity']:<15.3f}")
    
    # Overall average across all shapes
    overall_reward = np.mean([r['avg_reward'] for r in eval_results.values()])
    overall_coverage = np.mean([r['avg_coverage'] for r in eval_results.values()])
    overall_dist = np.mean([r['avg_dist_uniformity'] for r in eval_results.values()])
    overall_voronoi = np.mean([r['avg_voronoi_uniformity'] for r in eval_results.values()])
    
    print('-'*70)
    print(f"{'OVERALL':<10} {overall_reward:<15.4f} {overall_coverage:<15.3f} "
          f"{overall_dist:<15.3f} {overall_voronoi:<15.3f}")
    print('='*100 + '\n')
      
    # Export training logs and cleanup
    logger.export_scalars_to_json(str(log_dir / 'summary.json'))
    logger.close()
    plt.close('all')


if __name__ == '__main__':
    """Entry point for training script."""
    run(args)