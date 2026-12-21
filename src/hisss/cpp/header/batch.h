//
// Many games that are stepped and encoded together, in parallel threads.
//

#ifndef BATTLESNAKECPP_BATCH_H
#define BATTLESNAKECPP_BATCH_H

#include <vector>
#include "battlesnake.h"

// The arguments of init(), copied such that games can be reset later.
struct InitParams {
    int w, h, num_snakes, min_food, food_spawn_chance, init_turns_played;
    bool spawn_snakes_randomly;
    vector<int> snake_body_lengths;
    int max_body_length;
    vector<int> snake_bodies;
    int num_init_food;
    vector<int> food_spawns;
    vector<char> snake_alive;
    vector<int> snake_health, snake_len, max_health;
    bool wrapped, royale;
    int shrink_n_turns, hazard_damage;
    vector<char> init_hazards;
    bool constrictor, laser_enabled;
    int laser_body_damage, laser_head_damage;
};

struct BatchState {
    vector<GameState*> games;
    // the game that ended in the last step before it was reset automatically, nullptr if no game ended
    vector<GameState*> finals;
    InitParams params;
    int num_players;
    int num_threads;
    bool all_actions_legal;
    int reward_type;  // 0: standard rewards, 1: kill rewards
    double living_reward;
    double terminal_reward;
    bool auto_reset;
};

// Every function returns 0 on success and -1 if an exception occurred (no exception leaves a function).
BatchState* batch_create(int num_games, int num_threads, bool all_actions_legal, int reward_type,
                         double living_reward, double terminal_reward, bool auto_reset, const InitParams& params);
void batch_close(BatchState* batch);
// alive and at_turn: [games, players], legal: [games, players, 4], done: [games]
int batch_info(BatchState* batch, bool* alive, bool* at_turn, bool* legal, bool* done);
// actions: [games, players], rewards: [games, players], done: [games]. Returns i + 1 if an action of game i is not
// legal, then no game is stepped.
int batch_step(BatchState* batch, const int* actions, double* rewards, bool* done);
// which: [games] or nullptr for all games
int batch_reset(BatchState* batch, const bool* which);
int batch_set_seeds(BatchState* batch, const int* seeds);
// out: [games, players, x, y, z_out], zero for players that are not at turn. layer_codes: [z_raw], 0: keep, 1: times
// the view mask, 2: times the view mask of the food, 3: zero. With view_mask, the mask is the last layer.
int batch_encode(BatchState* batch, float* out, int x_dim, int y_dim, int z_raw, const bool* flags,
                 float fixed_food_spawn_chance, int view_radius, const int* layer_codes, bool view_mask);

#endif //BATTLESNAKECPP_BATCH_H
