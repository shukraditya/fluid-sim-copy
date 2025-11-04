"""A very rushed and simple interface that shows what the fluid sim does
"""

from fluid_sim.fluid import Fluid
import os
from numba import cuda
import numpy as np
import random

from pygame import surfarray
import pygame

# So that pygame dopesnt initialize sound (only useful on wsl systems i think)
os.environ['SDL_AUDIODRIVER'] = 'dsp'


class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.life = 255  # Alpha value for fading
        self.max_life = 255

    def update(self, vel_x_field, vel_y_field, grid_size):
        # Get velocity from fluid field
        grid_x = int(self.x)
        grid_y = int(self.y)

        if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
            index = grid_y + (grid_x * grid_size)
            if index < len(vel_x_field):
                vel_x = vel_x_field[index]
                vel_y = vel_y_field[index]

                # Move particle based on velocity field
                self.x += vel_x * 0.1
                self.y += vel_y * 0.1

                # Keep particles in bounds
                self.x = max(0, min(grid_size - 1, self.x))
                self.y = max(0, min(grid_size - 1, self.y))

        # Slow decay instead of fast fade
        self.life = max(50, self.life - 0.5)  # Minimum life of 50, very slow decay

    def draw(self, screen, color):
        if self.life > 0:
            # Simple circle drawing without alpha for better performance
            pygame.draw.circle(screen, color, (int(self.x), int(self.y)), 2)


def main():
    DIMENSION = 600

    WIDTH = HEIGHT = DIMENSION

    pygame.init()
    screen = pygame.display.set_mode([WIDTH, HEIGHT])
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 30)

    fluid = Fluid(WIDTH, 0.1, 0.00001, 0.00001)  # Much reduced diffusion for longer persistence

    # Initialize particle system
    particles = []
    max_particles = 1200

    # Add initial particles throughout the grid
    for _ in range(400):
        x = random.randint(50, WIDTH - 50)
        y = random.randint(50, HEIGHT - 50)
        particles.append(Particle(x, y))

    prev_x, prev_y = pygame.mouse.get_pos()
    running = True
    while running:
        # Did the user click the window close button?
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEMOTION:
                x, y = pygame.mouse.get_pos()
                change_x = x - prev_x
                change_y = y - prev_y
                # Only add velocity when mouse is pressed AND moving
                if pygame.mouse.get_pressed()[0] and (abs(change_x) > 1 or abs(change_y) > 1):
                    print(f"Mouse motion while pressed at ({x}, {y}), velocity: ({change_x}, {change_y})")
                    for i in range(-1, 2):
                        for j in range(-1, 2):
                            # Ensure coordinates stay within bounds
                            brush_x = max(0, min(WIDTH - 1, x + i))
                            brush_y = max(0, min(HEIGHT - 1, y + j))
                            # Add velocity to create motion
                            fluid.add_velocity(brush_x, brush_y, change_x * 2.0, change_y * 2.0)

                prev_x, prev_y = x, y

        # Continuously add fluid when mouse is pressed - this keeps it visible
        mouse_pressed = pygame.mouse.get_pressed()[0]  # Left mouse button
        if mouse_pressed:
            x, y = pygame.mouse.get_pos()
            print(f"Adding fluid at ({x}, {y})")
            # Add density continuously at mouse position
            for i in range(-3, 4):
                for j in range(-3, 4):
                    brush_x = max(0, min(WIDTH - 1, x + i))
                    brush_y = max(0, min(HEIGHT - 1, y + j))
                    # Distance-based falloff for smoother brush
                    distance = (i*i + j*j) ** 0.5
                    if distance <= 3:
                        amount = max(20, 100 - int(distance * 20))  # Stronger at center
                        fluid.add_density(brush_x, brush_y, amount)

            # Add particles when mouse is pressed (reduced rate)
            if len(particles) < max_particles:
                for _ in range(3):  # Reduced from 10 to 3 particles per frame
                    px = x + random.randint(-5, 5)
                    py = y + random.randint(-5, 5)
                    px = max(0, min(WIDTH - 1, px))
                    py = max(0, min(HEIGHT - 1, py))
                    particles.append(Particle(px, py))

        # Add multiple constant sources to ensure visibility
        center_x, center_y = WIDTH // 2, HEIGHT // 2
        fluid.add_density(center_x, center_y, 10)  # Larger continuous source at center

        # Add corner sources for better distribution
        fluid.add_density(100, 100, 5)
        fluid.add_density(WIDTH-100, 100, 5)
        fluid.add_density(100, HEIGHT-100, 5)
        fluid.add_density(WIDTH-100, HEIGHT-100, 5)

        fluid.step()

        # Clean up any numerical issues after simulation step
        fluid.density = np.nan_to_num(fluid.density, nan=0.0, posinf=100.0, neginf=0.0)
        fluid.vel_x = np.nan_to_num(fluid.vel_x, nan=0.0, posinf=50.0, neginf=-50.0)
        fluid.vel_y = np.nan_to_num(fluid.vel_y, nan=0.0, posinf=50.0, neginf=-50.0)

        # Add a minimum density floor to prevent complete dissipation
        fluid.density = np.maximum(fluid.density, 0.001)  # Minimum density of 0.001

        # Clamp values to reasonable ranges to prevent runaway
        fluid.density = np.clip(fluid.density, 0.001, 1000.0)  # Changed min from 0.0 to 0.001
        fluid.vel_x = np.clip(fluid.vel_x, -100.0, 100.0)
        fluid.vel_y = np.clip(fluid.vel_y, -100.0, 100.0)

        # Debug output to see what's happening
        max_density = np.max(fluid.density)
        total_density = np.sum(fluid.density)
        non_zero_count = np.count_nonzero(fluid.density)
        print(f"Max: {max_density:.3f}, Total: {total_density:.3f}, NonZero: {non_zero_count}, Particles: {len(particles)}")

        # Update particles with velocity field
        for particle in particles:
            particle.update(fluid.vel_x, fluid.vel_y, WIDTH)

        # Clean up old particles occasionally to prevent memory buildup
        if len(particles) > max_particles * 0.9:  # When at 90% capacity
            particles = [p for p in particles if p.life > 100]  # Remove very faded particles

        # Add new particles at constant sources (reduced rates)
        if len(particles) < max_particles:
            # Add particles at center occasionally
            if random.random() < 0.2:  # Reduced from 50% to 20% chance each frame
                particles.append(Particle(center_x + random.randint(-10, 10), center_y + random.randint(-10, 10)))

            # Add particles at corners occasionally
            if random.random() < 0.05:  # Reduced from 10% to 5% chance each frame
                corner_choices = [(100, 100), (WIDTH-100, 100), (100, HEIGHT-100), (WIDTH-100, HEIGHT-100)]
                cx, cy = random.choice(corner_choices)
                particles.append(Particle(cx + random.randint(-20, 20), cy + random.randint(-20, 20)))

        density = fluid.density.reshape(WIDTH, HEIGHT).copy()

        # Clean up any invalid values (NaN, infinity)
        density = np.nan_to_num(density, nan=0.0, posinf=255.0, neginf=0.0)

        # Enhance visual contrast and add color - make it extremely sensitive
        density = density * 1000  # Extreme amplification to see tiny values
        density = density.clip(0, 255)  # Clamp to valid color range

        # Convert to proper format for pygame (RGB format)
        density = density.astype(np.uint8)
        # Create RGB array where density becomes grayscale
        rgb_array = np.zeros((WIDTH, HEIGHT, 3), dtype=np.uint8)
        rgb_array[:, :, 0] = density  # Red channel
        rgb_array[:, :, 1] = density  # Green channel
        rgb_array[:, :, 2] = density  # Blue channel

        surfarray.blit_array(screen, rgb_array)

        # Draw particles on top of density field
        for particle in particles:
            # Color particles based on their life - from blue to white
            life_ratio = particle.life / 255.0
            color = (int(100 + 155 * life_ratio), int(150 + 105 * life_ratio), 255)
            particle.draw(screen, color)

        fps = font.render(str(int(clock.get_fps())), True,
                          pygame.Color('White'))
        screen.blit(fps, (50, 50))

        # Flip the display
        pygame.display.flip()
        clock.tick(144)

    pygame.quit()
