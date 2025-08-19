To run the file, open the “worlds” folder and run “TestingArena1”
  ○ The robot is very very slow (esspecially with no training) so I recommend running in fast forward speed
  ○ The robot runs for 20mins before resetting as a failsafe in the rare case it tips (If it tips early on then manually reset)
    ● You can find the control files in the “controllers” folder along with the state tables and the reward data
  ○ You can view the reward data by running plot_rewards.py (note: only <20hrs of training results in erratic rewards)
  ○ The focus for this project was the redundant control, path plotting, and how heading is kept and focused
    ● You can move the robot to a different location and it will still navigate to the next point
    ● You can change or add to the commands as you like (they are at the top of the spider_controller.py file)
