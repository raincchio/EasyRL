# from gym.envs.mujoco import HalfCheetahEnv, \
#     InvertedPendulumEnv, HumanoidEnv, \
#     HopperEnv, AntEnv, Walker2dEnv
# from gym.envs.mujoco.half_cheetah import HalfCheetahEnv
#
# a = HalfCheetahEnv()
# a.seed()
# a.close()
import time

import roboschool
import imageio
import gym
# name = "RoboschoolHumanoid-v1"
name ='HumanoidStandup-v2'
env = gym.make(name)
env.reset()
frames=[]
for _ in range(2000):
    # Render the environment
    frame = env.render(mode='rgb_array')
    frames.append(frame)

    if _%100==0:
        imageio.imwrite(f'./fig/{name}_{_}.png', frame)
    # print("Step: ", _)
    # Take a random action
    action = env.action_space.sample()

    # Step the environment forward
    observation, reward, done, info = env.step(action)
    # time.sleep(0.1)

    # If the episode is done, reset the environment
    if done:
        print("Step: ", _,'done')
        observation = env.reset()

# Close the environment
env.close()

# for i in range(0,1000,100):

# # Save frames as a video
# imageio.mimsave('cartpole_video.mp4', frames, fps=30)

