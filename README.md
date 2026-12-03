# hex-arena
Foraging experiment with three food boxes in a hexagonal arena

## Requirements
[`jarvis>=0.7`](https://github.com/lizhe07/jarvis/releases/tag/v0.7.0)
[`irc>=0.5`](https://github.com/XaqLab/irc-gym/tree/0.5)

## Foraging experiment as a partially observable Markov decision process (POMDP)
Three food boxes are placed in the environment, and the agent needs to navigate and interact with
them to get rewarded. Food state of a box is determined by the reward time randomly drawn from a
distribution after each interaction ('push'). The reward time distribution is Gamma distribution
with shape parameter ($k$, hazard rate) and scale parameter ($\tau$, expected value). Within each
session, the $\tau$ values of three boxes are different, representing different box qualities. The
food state of each box is not directly observable to the agent, but a color cue is displayed on the
box. Two different types of color cue are used: 'probability' cue that is computed based on the box
quality; 'temporal' cue that is computed based on current drawn reward time.

In the monkey experiment, the animal is placed in a hexagonal arena in which the food boxes are
mounted on three walls. In the human experiment, the subject uses joystick to move the cursor on the
monitor in which three patches represent the food boxes.
