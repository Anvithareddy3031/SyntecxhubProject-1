import heapq
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

class Maze:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.grid = []
        
        # Create grid coordinates
        for i in range(rows):
            for j in range(cols):
                self.grid.append((i, j))
        
        self.maze_map = {}
        
        # Initialize maze with all walls present
        for i in range(rows):
            for j in range(cols):
                self.maze_map[(i, j)] = {'E': True, 'W': True, 'N': True, 'S': True}
        
        # Create a simple maze
        self.CreateMaze()
    
    def CreateMaze(self):
        # Create a simple maze with a path from start to goal
        # Remove walls to create paths randomly
        for i in range(self.rows):
            for j in range(self.cols - 1):
                if np.random.random() > 0.3:  # 70% chance to create a horizontal path
                    self.maze_map[(i, j)]['E'] = False
                    self.maze_map[(i, j + 1)]['W'] = False
        
        for i in range(self.rows - 1):
            for j in range(self.cols):
                if np.random.random() > 0.3:  # 70% chance to create a vertical path
                    self.maze_map[(i, j)]['S'] = False
                    self.maze_map[(i + 1, j)]['N'] = False
        
        # Ensure start and goal are connected with a direct path
        start = (self.rows - 1, self.cols - 1)
        goal = (0, 0)
        
        # Create a guaranteed path from start to goal
        current = start
        while current != goal:
            if current[0] > goal[0]:
                self.maze_map[current]['N'] = False
                self.maze_map[(current[0] - 1, current[1])]['S'] = False
                current = (current[0] - 1, current[1])
            elif current[1] > goal[1]:
                self.maze_map[current]['W'] = False
                self.maze_map[(current[0], current[1] - 1)]['E'] = False
                current = (current[0], current[1] - 1)

def heuristic(cell, goal):
    """Manhattan distance heuristic"""
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

def aStar(maze):
    start = (maze.rows - 1, maze.cols - 1)
    goal = (0, 0)
    
    # Initialize data structures
    g_score = {cell: float('inf') for cell in maze.grid}
    g_score[start] = 0
    
    f_score = {cell: float('inf') for cell in maze.grid}
    f_score[start] = heuristic(start, goal)
    
    # Priority queue: (f_score, cell)
    open_set = []
    heapq.heappush(open_set, (f_score[start], start))
    
    # To reconstruct path
    came_from = {}
    
    # For visualization
    explored = set()
    
    while open_set:
        _, current = heapq.heappop(open_set)
        
        # Check if we reached the goal
        if current == goal:
            break
            
        explored.add(current)
        
        # Check all possible directions
        for direction in ['E', 'W', 'N', 'S']:
            if maze.maze_map[current][direction]:
                continue  # Wall exists, cannot move this direction
            
            # Calculate child cell based on direction
            if direction == 'E':
                child = (current[0], current[1] + 1)
            elif direction == 'W':
                child = (current[0], current[1] - 1)
            elif direction == 'N':
                child = (current[0] - 1, current[1])
            elif direction == 'S':
                child = (current[0] + 1, current[1])
            
            # Check if child is within maze bounds
            if child[0] < 0 or child[0] >= maze.rows or child[1] < 0 or child[1] >= maze.cols:
                continue
            
            # Calculate tentative g score
            tentative_g_score = g_score[current] + 1
            
            # If this path to child is better
            if tentative_g_score < g_score[child]:
                # This path is better, record it
                came_from[child] = current
                g_score[child] = tentative_g_score
                f_score[child] = g_score[child] + heuristic(child, goal)
                
                # Add to open set if not already there
                if child not in [item[1] for item in open_set]:
                    heapq.heappush(open_set, (f_score[child], child))
    
    # Reconstruct path if goal was reached
    if goal in came_from:
        path = []
        current = goal
        while current != start:
            path.append(current)
            current = came_from[current]
        path.append(start)
        path.reverse()
        return path, explored
    else:
        return None, explored  # No path found

def visualize_maze(maze, path=None, explored=None):
    """Visualize the maze and solution path"""
    # Create visualization grid
    vis_grid = np.zeros((maze.rows, maze.cols))
    
    # Mark explored cells
    if explored:
        for cell in explored:
            vis_grid[cell[0], cell[1]] = 1
    
    # Mark path
    if path:
        for cell in path:
            vis_grid[cell[0], cell[1]] = 2
    
    # Mark start and goal
    vis_grid[maze.rows-1, maze.cols-1] = 3  # Start
    vis_grid[0, 0] = 4  # Goal
    
    # Create custom colormap
    cmap = ListedColormap(['white', 'lightblue', 'red', 'green', 'yellow'])
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(vis_grid, cmap=cmap)
    
    # Add grid lines to show walls
    ax.set_xticks(np.arange(-0.5, maze.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, maze.rows, 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
    ax.tick_params(which="minor", size=0)
    
    # Remove axis labels
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='white', label='Unexplored'),
        Patch(facecolor='lightblue', label='Explored'),
        Patch(facecolor='red', label='Path'),
        Patch(facecolor='green', label='Start'),
        Patch(facecolor='yellow', label='Goal')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # Add title
    if path:
        plt.title(f"Maze Solution (Path length: {len(path)})")
    else:
        plt.title("Maze - No Path Found")
    
    plt.tight_layout()
    plt.show()

def print_maze_ascii(maze, path=None):
    """Print a simple ASCII representation of the maze"""
    print("\n" + "="*50)
    print("MAZE SOLVER USING A* SEARCH ALGORITHM")
    print("="*50)
    
    if path:
        print(f"✓ Path found! Length: {len(path)} steps")
    else:
        print("✗ No path found from start to goal!")
    
    print("\nMaze Layout (S=Start, G=Goal, *=Path, |=Wall):")
    print()
    
    for i in range(maze.rows):
        # Print top walls
        top_line = ""
        for j in range(maze.cols):
            top_line += "+"
            if maze.maze_map[(i, j)]['N']:
                top_line += "---"
            else:
                top_line += "   "
        top_line += "+"
        print(top_line)
        
        # Print side walls and cells
        mid_line = ""
        for j in range(maze.cols):
            if maze.maze_map[(i, j)]['W']:
                mid_line += "|"
            else:
                mid_line += " "
            
            # Mark cell content
            if (i, j) == (maze.rows-1, maze.cols-1):
                mid_line += " S "
            elif (i, j) == (0, 0):
                mid_line += " G "
            elif path and (i, j) in path:
                mid_line += " * "
            else:
                mid_line += "   "
        
        # Add right wall
        if maze.maze_map[(i, maze.cols-1)]['E']:
            mid_line += "|"
        else:
            mid_line += " "
        print(mid_line)
    
    # Print bottom wall
    bottom_line = ""
    for j in range(maze.cols):
        bottom_line += "+"
        if maze.maze_map[(maze.rows-1, j)]['S']:
            bottom_line += "---"
        else:
            bottom_line += "   "
    bottom_line += "+"
    print(bottom_line)
    
    # Print path details
    if path:
        print(f"\nPath from start to goal:")
        for i, cell in enumerate(path):
            if i == len(path) - 1:
                print(f"{cell} (GOAL)")
            elif i == 0:
                print(f"{cell} (START) -> ", end="")
            else:
                if i % 5 == 0:  # New line every 5 steps for readability
                    print(f"\n{cell} -> ", end="")
                else:
                    print(f"{cell} -> ", end="")

def print_search_stats(explored, path):
    """Print search statistics"""
    print("\n" + "-"*50)
    print("SEARCH STATISTICS")
    print("-"*50)
    print(f"Nodes explored: {len(explored)}")
    if path:
        print(f"Path length: {len(path)}")
        print(f"Search efficiency: {len(path)/len(explored)*100:.1f}%")
    else:
        print("No path found!")
    print("-"*50)

# Main execution
if __name__ == "__main__":
    print("Initializing Maze Solver...")
    
    # Create a maze
    maze_size = 5
    maze = Maze(maze_size, maze_size)
    
    print(f"Created {maze_size}x{maze_size} maze")
    print(f"Start: ({maze.rows-1}, {maze.cols-1})")
    print(f"Goal: (0, 0)")
    
    # Solve using A*
    print("\nSearching for path using A* algorithm...")
    path, explored = aStar(maze)
    
    # Print results
    print_maze_ascii(maze, path)
    print_search_stats(explored, path)
    
    # Visualize the maze and solution
    print("\nGenerating visualization...")
    visualize_maze(maze, path, explored)
    
    print("\nDone!")