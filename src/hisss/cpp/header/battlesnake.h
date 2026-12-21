//
// Created by mahla on 26/10/2022.
//

#ifndef BATTLESNAKECPP_BATTLESNAKE_H
#define BATTLESNAKECPP_BATTLESNAKE_H

#include <utility>
#include <deque>
#include <unordered_map>
#include <vector>
#include <list>
#include <random>

using namespace std;
using Coord = pair<int, int>;

void set_global_seed(int seed);  // seeds the random number generators of new games

enum DeathCause {
    DEATH_NONE = 0,
    DEATH_WALL = 1,
    DEATH_STARVATION = 2,
    DEATH_SELF = 3,
    DEATH_BODY = 4,
    DEATH_HEAD = 5,
    DEATH_HAZARD = 6,
    DEATH_LASER = 7,
};

struct Snake{
    Snake(int id, bool alive, int health, int length, int w, int h, int max_health, deque<Coord> spawn_pos);
    Snake(const Snake& other);
    ~Snake();
    Snake& operator=(const Snake& other);
    int id;
    bool alive;
    int health;
    // Logical length of the snake (number of body segments in the official rules). If length > body.size(), the
    // tail is "stacked" (e.g. at the start of the game or after eating) and stays in place during the next move.
    int length;
    int max_health;
    int death_cause;   // DeathCause value, 0 if alive
    int death_turn;    // turn when eliminated, -1 if alive
    int killer_id;     // id of killing snake, -1 if none
    int last_move;     // direction of the last move, -1 if the snake did not move yet
    std::deque<Coord> body;  // unique body cells, head first
    std::vector<bool> board; //true if allocated by body (the head is only drawn after the eliminations of a turn)
};

// A laser fired by a snake after eating food (laser mode).
struct Laser{
    int shooter;          // id of the shooting snake
    Coord origin;         // head of the shooter, not part of the cells
    int direction;        // direction of the laser (UP, RIGHT, DOWN, LEFT)
    vector<Coord> cells;  // all cells hit by the laser
};

struct GameState{
    GameState(int w, int h, int num_snakes, int min_food, int food_spawn_chance, int init_turns_played,
              deque<deque<Coord>> snake_bodies, list<Coord> food_spawns, list<int> food_spawn_turn_values,
              bool* snake_alive, int* snake_health, int* snake_len, int* max_health,
              bool wrapped, bool royale, int shrink_n_turns, int hazard_damage, vector<bool> init_hazards,
              bool constrictor, bool laser_enabled, int laser_body_damage, int laser_head_damage);
    GameState(const GameState& other);
    ~GameState();
    GameState& operator=(const GameState& other);
    int turn;
    int w;
    int h;
    int num_snakes;
    int min_food;
    int food_spawn_chance;
    list<Coord> food;
    list<int> food_spawn_turns;
    deque<Snake*> snakes;
    bool wrapped;
    bool royale;
    int shrink_n_turns;
    int hazard_damage;
    vector<bool> hazards;
    bool constrictor;
    bool laser_enabled;
    int laser_body_damage;
    int laser_head_damage;
    vector<Laser> lasers;  // lasers fired in the last turn
    // random number generators of this game: start positions and food, and shrinking in the royale mode
    mt19937 rng;
    mt19937 rng_royale;
};

GameState* init(int w, int h, int num_snakes, int min_food, int food_spawn_chance, int init_turns_played,
                bool spawn_snakes_randomly, int* snake_body_lengths, int max_body_length, int* snake_bodies,
                int num_init_food, int* food_spawns, int* food_spawn_turn_values,
                bool* snake_alive, int* snake_health, int* snake_len,
                int* max_health, bool wrapped, bool royale, int shrink_n_turns, int hazard_damage, bool* init_hazards,
                bool constrictor, bool laser_enabled, int laser_body_damage, int laser_head_damage,
                GameState* rng_source);
void set_game_seed(GameState* state, int seed);
GameState* clone(GameState* state);
void step(GameState* state, int* actions);
void close(GameState* state);
void legal_actions(GameState* state, int snake_id, int* actions);
void add_laser(GameState* state, int shooter, int origin_x, int origin_y, int direction, int num_cells,
               const int* cells);



#endif //BATTLESNAKECPP_BATTLESNAKE_H
