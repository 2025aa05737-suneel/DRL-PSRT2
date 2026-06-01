import time
import random

class Grid_Env:
    def __init__(self):
        self.grid = [
            ['S', 'F', 'F', 'D', 'R'],
            ['F', 'X', 'W', 'D', 'F'],
            ['F', 'F', 'F', 'X', 'F'],
            ['D', 'W', 'C', 'F', 'F'],
            ['R', 'F', 'F', 'F', 'F']
        ]
        

        self.rescue_points = [[0, 4], [4, 0]] # row, col
        self.drone_position = [0, 0] 
        self.max_battery = 10
        self.battery = self.max_battery
        self.step_count = 0
        self.wind_prob = 0.2  # 20% chance of wind affecting the drone
        self.end = False
        self.total_rewards = 0


    def print_grid(self):
        for row in self.grid:
            print("  ".join(row))

    def state(self):
        rp1, rp2 = 1, 1
        if self.rescue_points[0] == None:
            rp1 = 0
        if self.rescue_points[1] == None:
            rp2 = 0

        return (self.drone_position[0], self.drone_position[1], self.battery, rp1, rp2)
    
    def step(self, action, wind_effect=True):
        old_position = self.drone_position.copy()
        reward = -1  # default step penalty 
        self.step_count += 1

        if self.grid[self.drone_position[0]][self.drone_position[1]] == 'W' and random.random() < self.wind_prob and wind_effect:
            # Wind pushes the drone in a random direction
            action = random.choice([0, 1, 2, 3])  # Up, Down, Left, Right

        # Define movement based on action
        if action == 0:  # Up
            self.drone_position[0] = max(0, self.drone_position[0] - 1)
        elif action == 1:  # Down
            self.drone_position[0] = min(len(self.grid) - 1, self.drone_position[0] + 1)
        elif action == 2:  # Left
            self.drone_position[1] = max(0, self.drone_position[1] - 1)
        elif action == 3:  # Right
            self.drone_position[1] = min(len(self.grid[0]) - 1, self.drone_position[1] + 1) 
        elif action == 4:  # Stay
            pass  # No movement

        if self.grid[self.drone_position[0]][self.drone_position[1]] == 'X':
            self.drone_position = old_position  # Revert to old position

        if self.grid[self.drone_position[0]][self.drone_position[1]] == 'D':
            reward = -10  # penalty for being in a dangerous zone

        if self.grid[self.drone_position[0]][self.drone_position[1]] == 'R':
            reward = 20  # reward for reaching a rescue point
            if self.drone_position == self.rescue_points[0]:
                self.rescue_points[0] = None  # Mark as rescued
                self.grid[self.drone_position[0]][self.drone_position[1]] = 'F'
            elif self.drone_position == self.rescue_points[1]:
                self.rescue_points[1] = None  # Mark as rescued
                self.grid[self.drone_position[0]][self.drone_position[1]] = 'F'

        if self.grid[self.drone_position[0]][self.drone_position[1]] == 'C':
            if self.grid[old_position[0]][old_position[1]] != 'C':  # Only reward if not already on a charging station
                reward = 5  # reward for reaching the charging station
            
            if action == 4:  # Stay action
                #if self.battery < self.max_battery:
                 #   reward = 5  # reward for recharging
                self.battery = min(self.battery + 2, self.max_battery)  # Recharge battery
                

        else:
            self.battery -= 1  # Decrease battery for any action other than staying on a charging station

        self.total_rewards += reward
        if self.battery == 0:
            reward = -20  # Additional penalty for running out of battery

        return self.state(), reward, self.is_done()

    def is_done(self):
        if self.rescue_points[0] == None and self.rescue_points[1] == None:
            return True  # All rescue points have been rescued
        if self.battery <= 0:
            return True  # Drone has run out of battery
        if self.step_count >= 50:
            return True  # Maximum steps reached
        return False
    
    def reset(self):
        self.grid = [
            ['S', 'F', 'F', 'D', 'R'],
            ['F', 'X', 'W', 'D', 'F'],
            ['F', 'F', 'F', 'X', 'F'],
            ['D', 'W', 'C', 'F', 'F'],
            ['R', 'F', 'F', 'F', 'F']
        ]
        self.drone_position = [0, 0]
        self.battery = self.max_battery
        self.step_count = 0
        self.end = False
        self.rescue_points = [[0, 4], [4, 0]]
        self.total_rewards = 0
        
        return self.state()
    
    def is_terminal_state(self, state):
        if state[3] and state[4] == 0:
            return True  # All rescue points have been rescued
        if state[2] <= 0:
            return True  # Drone has run out of battery
        return False
 class ValueIterationAgent:
    def __init__(self, env: Grid_Env):
        self.env = env
        self.values = {}  # state -> value
        self.policy = {}  # state -> action
        self.gamma = 0.99  # discount factor
        self.theta = 0.01  # convergence threshold
        self.actions = [0, 1, 2, 3, 4]  # Up, Down, Left, Right, Stay
        self.states = []
        for row in range(len(env.grid)):
            for col in range(len(env.grid[0])):
                for battery in range(env.max_battery + 1):
                    for rp1 in [0, 1]:
                        for rp2 in [0, 1]:
                            self.states.append((row, col, battery, rp1, rp2))
                            self.values[(row, col, battery, rp1, rp2)] = 0.0  # Initialize values to zero

    def transitions(self, state, action):
        # This function should return a list of (probability, next_state, reward) tuples
        self.env.reset()  # Reset environment to initial state
        self.env.drone_position = [state[0], state[1]]
        self.env.battery = state[2]

        transitions = []
        if state[3] == 1:
            self.env.rescue_points[0] = [0, 4]
        else:            
            self.env.rescue_points[0] = None
            self.env.grid[0][4] = 'F'  # Clear rescue point from grid if not present
        if state[4] == 1:
            self.env.rescue_points[1] = [4, 0]
        else:
            self.env.rescue_points[1] = None
            self.env.grid[4][0] = 'F'  # Clear rescue point from grid if not present

        if self.env.grid[self.env.drone_position[0]][self.env.drone_position[1]] == 'W':
            if action != 4:  # Stay action is not affected by wind
                for wind_action in [0, 1, 2, 3]:  # Up, Down, Left, Right
                    self.env.drone_position = [state[0], state[1]]  # Reset to original position
                    ns, r, e = self.env.step(wind_action,wind_effect=False)  # Apply wind effect
                    if wind_action == action:
                        transitions.append((1 - self.env.wind_prob * 0.75, ns, r, e))  # Original action has higher probability
                    else:
                        transitions.append((self.env.wind_prob/4, ns, r, e))  # Each wind action has equal probability
            else:
                self.env.drone_position = [state[0], state[1]] 
                ns, r, e = self.env.step(action, wind_effect=False)  # Stay action is not affected by wind
                transitions.append((0.8, ns, r, e))  # Deterministic

                for wind_action in [0, 1, 2, 3]:  # Up, Down, Left, Right
                    self.env.drone_position = [state[0], state[1]]  # Reset to original position
                    ns, r, e = self.env.step(wind_action,wind_effect=False)  # Apply wind effect
                    transitions.append((self.env.wind_prob/4, ns, r, e))  # Each wind action has equal probability
                
                

                    
        else:
            ns, r, e = self.env.step(action, wind_effect=False)  # No wind effect
            transitions.append((1.0, ns, r, e))  # Deterministic transition

        return transitions
        

    def value_iteration(self):

        iteration = 0
        while True:

            delta = 0
            new_values = self.values.copy()
            start_time = time.time()  # Create a copy of current values to update simultaneously

            for state in self.states:

                old_v = self.values[state]

                action_values = []

                for action in self.actions:

                    q = 0

                    for prob, next_state, reward, end in self.transitions(state, action):

                        if self.env.is_terminal_state(next_state):
                            q += prob * reward  # No future value if next state is terminal
                        else:   

                            q += prob * (
                                reward
                                + self.gamma * self.values[next_state]
                            )

                    action_values.append(q)

                new_values[state] = max(action_values)
                self.policy[state] = self.actions[action_values.index(new_values[state])]

                delta = max(
                    delta,
                    abs(old_v - new_values[state])
                )

            self.values = new_values  # Update values after all states have been considered
            iteration += 1

            print(f"Iteration {iteration}, Delta: {delta:.4f}")
            if delta < self.theta:
                break        
            
        end_time = time.time()
        print(f"Value iteration converged in {iteration} iterations and {end_time - start_time:.2f} seconds.")

    def simulate_policy(self, policy=None, max_steps=50, ignore_wind=False, verbose=True):
        if policy is None:
            policy = self.policy

        env = Grid_Env()
        state = env.reset()
        trajectory = []
        total_reward = 0

        for step in range(max_steps):
            if env.is_done():
                break

            action = policy.get(tuple(state), 4)
            if ignore_wind:
                next_state, reward, done = env.step(action, wind_effect=False)
            else:
                next_state, reward, done = env.step(action)

            trajectory.append({
                'step': step,
                'state': tuple(state),
                'action': action,
                'reward': reward,
                'next_state': tuple(next_state),
                'done': done,
            })
            total_reward += reward
            state = next_state

            if verbose:
                print(f"Step {step}: state={trajectory[-1]['state']} action={action} reward={reward} next={trajectory[-1]['next_state']} done={done}")
                env.print_grid()
                print()

            if done:
                break

        return {
            'trajectory': trajectory,
            'total_reward': total_reward,
            'steps': len(trajectory),
            'final_state': tuple(state),
            'done': env.is_done(),
            }    
agent = ValueIterationAgent(Grid_Env())
agent.value_iteration()
agent.simulate_policy(verbose=True)
