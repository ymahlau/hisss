//
// Many games that are stepped and encoded together, in parallel threads.
//
// The worker threads only live during a single call: every call starts its threads and joins all of them before it
// returns. No thread survives a call, so there is nothing to shut down, an interrupted Python program does not leave
// threads behind, and a forked process can use a batch. Exceptions are caught inside the threads and reported as a
// return value, they never terminate the program.
//

#include <algorithm>
#include <atomic>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../header/batch.h"
#include "../header/battlesnake.h"
#include "../header/battlesnake_helper.h"

using namespace std;

namespace {

// Calls fn(i) for i in [0, n), split in blocks over at most num_threads threads, the calling thread works on the first
// block. Returns false if fn threw an exception. All threads are joined before the function returns.
template <typename F>
bool parallel_for(int n, int num_threads, int min_per_thread, F fn){
    if (n <= 0) return true;
    int threads = std::max(1, std::min(num_threads, (n + min_per_thread - 1) / min_per_thread));
    std::atomic<bool> failed(false);
    auto work = [&](int begin, int end){
        try {
            for (int i = begin; i < end; i++){
                if (failed.load()) return;
                fn(i);
            }
        } catch (...) {
            failed.store(true);
        }
    };
    int block = (n + threads - 1) / threads;
    vector<std::thread> pool;
    int next = block;  // the first block belongs to the calling thread
    try {
        for (int t = 1; t < threads and next < n; t++){
            int begin = next;
            int end = std::min(n, begin + block);
            pool.emplace_back(work, begin, end);
            next = end;
        }
    } catch (...) {
        // no new thread could be started, the calling thread does the remaining work
    }
    work(0, std::min(block, n));
    if (next < n) work(next, n);
    for (auto& t: pool) t.join();
    return not failed.load();
}

GameState* init_from(const InitParams& p, GameState* rng_source){
    auto ptr = [](const vector<int>& v) -> int* { return v.empty() ? nullptr : const_cast<int*>(v.data()); };
    return init(p.w, p.h, p.num_snakes, p.min_food, p.food_spawn_chance, p.init_turns_played,
                p.spawn_snakes_randomly, ptr(p.snake_body_lengths), p.max_body_length, ptr(p.snake_bodies),
                p.num_init_food, ptr(p.food_spawns), nullptr,
                reinterpret_cast<bool*>(const_cast<char*>(p.snake_alive.data())),
                ptr(p.snake_health), ptr(p.snake_len), ptr(p.max_health), p.wrapped, p.royale, p.shrink_n_turns,
                p.hazard_damage, reinterpret_cast<bool*>(const_cast<char*>(p.init_hazards.data())),
                p.constrictor, p.laser_enabled, p.laser_body_damage, p.laser_head_damage, rng_source);
}

// Players at turn: alive and with at least one legal action (every action is legal with all_actions_legal).
void player_status(GameState* g, bool all_actions_legal, bool* alive, bool* at_turn, bool* legal){
    int num_players = g->num_snakes;
    for (int p = 0; p < num_players; p++){
        alive[p] = g->snakes.at(p)->alive;
        bool any = false;
        if (alive[p]){
            if (all_actions_legal){
                for (int a = 0; a < 4; a++) legal[4 * p + a] = true;
                any = true;
            } else {
                int actions[4] = {0, 0, 0, 0};
                legal_actions(g, p, actions);
                for (int a = 0; a < 4; a++){
                    legal[4 * p + a] = actions[a] != 0;
                    any = any or actions[a] != 0;
                }
            }
        } else {
            for (int a = 0; a < 4; a++) legal[4 * p + a] = false;
        }
        at_turn[p] = any;
    }
}

bool is_terminal(const bool* at_turn, int num_players){
    int count = 0;
    for (int p = 0; p < num_players; p++) count += at_turn[p];
    return num_players == 1 ? count == 0 : count <= 1;
}

// the rewards of a step, the same as the reward functions in hisss.game.rewards
void compute_rewards(const BatchState* batch, const bool* before, const bool* after, double* rewards){
    int n = batch->num_players;
    int num_before = 0, num_after = 0, num_died = 0;
    for (int p = 0; p < n; p++){
        rewards[p] = 0;
        num_before += before[p];
        num_after += after[p];
        num_died += before[p] and not after[p];
    }
    if (num_after == 0) return;  // if everyone died, then nobody gets any reward
    if (batch->reward_type == 0){
        for (int p = 0; p < n; p++){
            if (before[p] and not after[p]) rewards[p] = -batch->terminal_reward;
        }
        if (num_after == 1){
            for (int p = 0; p < n; p++){
                if (after[p]) rewards[p] = batch->terminal_reward;
            }
            return;
        }
        for (int p = 0; p < n; p++){
            if (after[p]) rewards[p] = batch->living_reward;
        }
        return;
    }
    // kill rewards
    if (num_died == 0) return;
    double died_reward = 0, alive_reward = 0;
    if (num_before == 4 and num_after == 3){ died_reward = -1; alive_reward = 1.0 / 3; }
    else if (num_before == 4 and num_after == 2){ died_reward = -2.0 / 3; alive_reward = 2.0 / 3; }
    else if (num_before == 4 and num_after == 1){ died_reward = -1.0 / 3; alive_reward = 1; }
    else if (num_before == 3 and num_after == 2){ died_reward = -2.0 / 3; alive_reward = 1.0 / 3; }
    else if (num_before == 3 and num_after == 1){ died_reward = -1.0 / 3; alive_reward = 2.0 / 3; }
    else if (num_before == 2 and num_after == 1){ died_reward = -1.0 / 3; alive_reward = 1.0 / 3; }
    for (int p = 0; p < n; p++){
        if (before[p] and not after[p]) rewards[p] = died_reward;
        if (after[p]) rewards[p] = alive_reward;
    }
}

// Transforms a mask of board cells ([x * h + y]) into the coordinates of an observation without symmetry, the same as
// BattleSnakeGame._board_to_obs_mask. Cells outside of the board are zero.
void board_to_obs(GameState* g, int player, bool centered, const vector<char>& board, int x_dim, int y_dim,
                  vector<float>& out){
    int w = g->w, h = g->h;
    int x_off, y_off;
    if (centered){
        Coord head = g->snakes.at(player)->body.front();
        x_off = w - head.first - 1;
        y_off = h - head.second - 1;
    } else if (g->wrapped){
        x_off = 0;
        y_off = 0;
    } else {
        x_off = 1;
        y_off = 1;
    }
    vector<pair<int, int>> offsets = {{x_off, y_off}};
    if (g->wrapped and centered){
        offsets.clear();
        for (int dx: {-w, 0, w}) for (int dy: {-h, 0, h}) offsets.emplace_back(x_off + dx, y_off + dy);
    }
    std::fill(out.begin(), out.end(), 0.0f);
    for (const auto& offset: offsets){
        for (int bx = 0; bx < w; bx++){
            int ox = bx + offset.first;
            if (ox < 0 or ox >= x_dim) continue;
            for (int by = 0; by < h; by++){
                int oy = by + offset.second;
                if (oy < 0 or oy >= y_dim) continue;
                if (board[bx * h + by]) out[ox * y_dim + oy] = 1.0f;
            }
        }
    }
}

}  // namespace


BatchState* batch_create(int num_games, int num_threads, bool all_actions_legal, int reward_type,
                         double living_reward, double terminal_reward, bool auto_reset, const InitParams& params){
    auto* batch = new BatchState();
    batch->params = params;
    batch->num_players = params.num_snakes;
    batch->num_threads = std::max(1, num_threads);
    batch->all_actions_legal = all_actions_legal;
    batch->reward_type = reward_type;
    batch->living_reward = living_reward;
    batch->terminal_reward = terminal_reward;
    batch->auto_reset = auto_reset;
    // the games are created one after another, such that their random numbers do not depend on the threads
    try {
        for (int i = 0; i < num_games; i++){
            GameState* g = init_from(params, nullptr);
            if (g == nullptr) throw std::runtime_error("snakes cannot be placed");
            batch->games.push_back(g);
            batch->finals.push_back(nullptr);
        }
    } catch (...) {
        batch_close(batch);
        return nullptr;
    }
    return batch;
}

void batch_close(BatchState* batch){
    if (batch == nullptr) return;
    for (GameState* g: batch->games) delete g;
    for (GameState* g: batch->finals) delete g;
    delete batch;
}

int batch_info(BatchState* batch, bool* alive, bool* at_turn, bool* legal, bool* done){
    int n = batch->num_players;
    bool ok = parallel_for((int) batch->games.size(), batch->num_threads, 64, [&](int i){
        player_status(batch->games[i], batch->all_actions_legal, alive + i * n, at_turn + i * n, legal + i * n * 4);
        done[i] = is_terminal(at_turn + i * n, n);
    });
    return ok ? 0 : -1;
}

int batch_step(BatchState* batch, const int* actions, double* rewards, bool* done){
    int n = batch->num_players;
    int num_games = (int) batch->games.size();
    // first check all actions, an illegal action leaves every game unchanged
    std::atomic<int> first_illegal(num_games);
    bool ok = parallel_for(num_games, batch->num_threads, 64, [&](int i){
        vector<char> alive(n), at_turn(n), legal(4 * n);
        GameState* g = batch->games[i];
        player_status(g, batch->all_actions_legal, reinterpret_cast<bool*>(alive.data()),
                      reinterpret_cast<bool*>(at_turn.data()), reinterpret_cast<bool*>(legal.data()));
        if (is_terminal(reinterpret_cast<bool*>(at_turn.data()), n)) return;
        for (int p = 0; p < n; p++){
            if (not at_turn[p]) continue;
            int a = actions[i * n + p];
            if (a < 0 or a > 3 or not legal[4 * p + a]){
                int current = first_illegal.load();
                while (i < current and not first_illegal.compare_exchange_weak(current, i)) {}
            }
        }
    });
    if (not ok) return -1;
    if (first_illegal.load() < num_games) return first_illegal.load() + 1;
    ok = parallel_for(num_games, batch->num_threads, 64, [&](int i){
        vector<char> alive(n), before(n), after(n), legal(4 * n);
        vector<int> step_actions(n, 0);
        GameState* g = batch->games[i];
        delete batch->finals[i];
        batch->finals[i] = nullptr;
        player_status(g, batch->all_actions_legal, reinterpret_cast<bool*>(alive.data()),
                      reinterpret_cast<bool*>(before.data()), reinterpret_cast<bool*>(legal.data()));
        if (is_terminal(reinterpret_cast<bool*>(before.data()), n)){
            // a finished game without automatic reset does not change
            for (int p = 0; p < n; p++) rewards[i * n + p] = 0;
            done[i] = true;
            return;
        }
        for (int p = 0; p < n; p++){
            if (before[p]) step_actions[p] = actions[i * n + p];
        }
        step(g, step_actions.data());
        player_status(g, batch->all_actions_legal, reinterpret_cast<bool*>(alive.data()),
                      reinterpret_cast<bool*>(after.data()), reinterpret_cast<bool*>(legal.data()));
        done[i] = is_terminal(reinterpret_cast<bool*>(after.data()), n);
        compute_rewards(batch, reinterpret_cast<bool*>(before.data()), reinterpret_cast<bool*>(after.data()),
                        rewards + i * n);
        if (done[i] and batch->auto_reset){
            GameState* fresh = init_from(batch->params, g);  // the new game continues the random numbers
            if (fresh == nullptr) throw std::runtime_error("snakes cannot be placed");
            batch->finals[i] = g;
            batch->games[i] = fresh;
        }
    });
    return ok ? 0 : -1;
}

int batch_reset(BatchState* batch, const bool* which){
    bool ok = parallel_for((int) batch->games.size(), batch->num_threads, 64, [&](int i){
        if (which != nullptr and not which[i]) return;
        GameState* fresh = init_from(batch->params, batch->games[i]);
        if (fresh == nullptr) throw std::runtime_error("snakes cannot be placed");
        delete batch->games[i];
        batch->games[i] = fresh;
        delete batch->finals[i];
        batch->finals[i] = nullptr;
    });
    return ok ? 0 : -1;
}

int batch_set_seeds(BatchState* batch, const int* seeds){
    for (size_t i = 0; i < batch->games.size(); i++) set_game_seed(batch->games[i], seeds[i]);
    return 0;
}

int batch_encode(BatchState* batch, float* out, int x_dim, int y_dim, int z_raw, const bool* flags,
                 float fixed_food_spawn_chance, int view_radius, const int* layer_codes, bool view_mask){
    int n = batch->num_players;
    int z_out = z_raw + (view_mask ? 1 : 0);
    size_t obs_size = (size_t) x_dim * y_dim * z_out;
    bool ok = parallel_for((int) batch->games.size(), batch->num_threads, 1, [&](int i){
        GameState* g = batch->games[i];
        vector<char> alive(n), at_turn(n), legal(4 * n);
        player_status(g, batch->all_actions_legal, reinterpret_cast<bool*>(alive.data()),
                      reinterpret_cast<bool*>(at_turn.data()), reinterpret_cast<bool*>(legal.data()));
        if (is_terminal(reinterpret_cast<bool*>(at_turn.data()), n)) return;  // observations stay zero
        vector<float> raw((size_t) x_dim * y_dim * z_raw);
        vector<float> mask((size_t) x_dim * y_dim, 1.0f), food_mask((size_t) x_dim * y_dim, 1.0f);
        vector<char> visible(g->w * g->h), food_visible(g->w * g->h);
        for (int p = 0; p < n; p++){
            if (not at_turn[p]) continue;
            std::fill(raw.begin(), raw.end(), 0.0f);
            construct_custom_encoding(
                g, raw.data(), flags[0], flags[1], flags[2], flags[3], flags[4], p, flags[5], flags[6], flags[7],
                flags[8], flags[9], flags[10], flags[11], flags[12], flags[13], flags[14], flags[15], flags[16],
                flags[17], flags[18], fixed_food_spawn_chance, false, false, nullptr
            );
            if (view_radius >= 0){
                // visible: within the view radius of the head (not wrapped) and the cells of the lasers
                Coord head = g->snakes.at(p)->body.front();
                for (int x = 0; x < g->w; x++){
                    for (int y = 0; y < g->h; y++){
                        visible[x * g->h + y] = std::abs(x - head.first) + std::abs(y - head.second) <= view_radius;
                    }
                }
                for (const Laser& l: g->lasers){
                    for (const Coord& c: l.cells) visible[c.first * g->h + c.second] = 1;
                }
                // food that spawned in this turn is visible for all snakes
                food_visible = visible;
                auto turn_it = g->food_spawn_turns.begin();
                for (const Coord& f: g->food){
                    if (turn_it != g->food_spawn_turns.end() and *turn_it == g->turn){
                        food_visible[f.first * g->h + f.second] = 1;
                    }
                    if (turn_it != g->food_spawn_turns.end()) ++turn_it;
                }
                board_to_obs(g, p, flags[11], visible, x_dim, y_dim, mask);
                board_to_obs(g, p, flags[11], food_visible, x_dim, y_dim, food_mask);
            }
            float* dst = out + ((size_t) i * n + p) * obs_size;
            for (int x = 0; x < x_dim; x++){
                for (int y = 0; y < y_dim; y++){
                    size_t cell = (size_t) x * y_dim + y;
                    for (int z = 0; z < z_raw; z++){
                        float v = raw[cell * z_raw + z];
                        int code = layer_codes[z];
                        if (code == 1) v *= mask[cell];
                        else if (code == 2) v *= food_mask[cell];
                        else if (code == 3) v = 0.0f;
                        dst[cell * z_out + z] = v;
                    }
                    if (view_mask) dst[cell * z_out + z_raw] = mask[cell];
                }
            }
        }
    });
    return ok ? 0 : -1;
}
