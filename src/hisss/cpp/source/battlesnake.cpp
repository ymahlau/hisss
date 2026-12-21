//
// Created by mahla on 26/10/2022.
//
#include <utility>
#include <random>
#include <algorithm>

#include "../header/battlesnake.h"
#include "../header/battlesnake_helper.h"

#include <mutex>

using namespace std;

// Templates of the random number generators of new games. Every new game copies them (see init), afterwards a game
// only uses its own generators. The mutex makes the creation of games thread-safe.
static random_device global_random_device;
static mt19937 global_rng(global_random_device());
static mt19937 global_rng_royale(global_random_device());
static std::mutex global_rng_mutex;

void set_global_seed(int seed){
    std::lock_guard<std::mutex> lock(global_rng_mutex);
    global_rng.seed(seed);
    global_rng_royale.seed(seed);
}

static void new_game_rngs(mt19937& rng, mt19937& rng_royale){
    std::lock_guard<std::mutex> lock(global_rng_mutex);
    rng = global_rng;
    rng_royale = global_rng_royale;
    // the templates continue with an independent stream, such that the next game is different
    global_rng.seed(global_rng());
    global_rng_royale.seed(global_rng_royale());
}

void set_game_seed(GameState* state, int seed){
    state->rng.seed(seed);
    state->rng_royale.seed(seed);
}

Snake::Snake(
        int id,
        bool alive,
        int health,
        int length,
        int w,
        int h,
        int max_health,
        deque<Coord> spawn_pos
):
        id(id),
        alive(alive),
        health(health),
        length(length),
        max_health(max_health),
        death_cause(DEATH_NONE),
        death_turn(-1),
        killer_id(-1),
        last_move(-1),
        body(std::move(spawn_pos)),
        board(w*h, false)
{
    for (Coord& c: body){
        // bodies of eliminated snakes may contain a head outside the board
        if (c.first < 0 or c.second < 0 or c.first >= w or c.second >= h) continue;
        board[c.second * w + c.first] = true;
    }
}

Snake::Snake(const Snake& other):
    body(other.body),
    board(other.board)
{
    id = other.id;
    alive = other.alive;
    health = other.health;
    length = other.length;
    max_health = other.max_health;
    death_cause = other.death_cause;
    death_turn = other.death_turn;
    killer_id = other.killer_id;
    last_move = other.last_move;
}

Snake::~Snake(){
    body.clear();
    board.clear();
}

Snake& Snake::operator=(const Snake& other){
    id = other.id;
    alive = other.alive;
    health = other.health;
    length = other.length;
    max_health = other.max_health;
    death_cause = other.death_cause;
    death_turn = other.death_turn;
    killer_id = other.killer_id;
    last_move = other.last_move;
    body.clear();
    body = other.body;
    board.clear();
    board = other.board;
    return *this;
}

GameState::GameState(
        int w,
        int h,
        int num_snakes,
        int min_food,
        int food_spawn_chance,
        int init_turns_played,
        deque<deque<Coord>> snake_bodies,
        list<Coord> food_spawns,
        list<int> food_spawn_turn_values,
        bool* snake_alive,
        int* snake_health,
        int* snake_len,
        int* max_health,
        bool wrapped,
        bool royale,
        int shrink_n_turns,
        int hazard_damage,
        vector<bool> init_hazards,
        bool constrictor,
        bool laser_enabled,
        int laser_body_damage,
        int laser_head_damage
):
        turn(init_turns_played),
        w(w),
        h(h),
        num_snakes(num_snakes),
        min_food(min_food),
        food_spawn_chance(food_spawn_chance),
        food(std::move(food_spawns)),
        food_spawn_turns(std::move(food_spawn_turn_values)),
        wrapped(wrapped),
        royale(royale),
        shrink_n_turns(shrink_n_turns),
        hazard_damage(hazard_damage),
        hazards(std::move(init_hazards)),
        constrictor(constrictor),
        laser_enabled(laser_enabled),
        laser_body_damage(laser_body_damage),
        laser_head_damage(laser_head_damage)
{
    //init snakes
    for (int i = 0; i < num_snakes; i++){
        auto* s = new Snake(i, snake_alive[i], snake_health[i], snake_len[i], w, h, max_health[i], snake_bodies[i]);
        snakes.push_back(s);
    }
}

GameState::GameState(const GameState& other):
    food(other.food),
    food_spawn_turns(other.food_spawn_turns),
    hazards(other.hazards),
    lasers(other.lasers),
    rng(other.rng),
    rng_royale(other.rng_royale)
{
    turn = other.turn;
    w = other.w;
    h = other.h;
    num_snakes = other.num_snakes;
    min_food = other.min_food;
    food_spawn_chance = other.food_spawn_chance;
    for (auto& sp: other.snakes){
        auto* s = new Snake(*sp);
        snakes.push_back(s);
    }
    wrapped = other.wrapped;
    royale = other.royale;
    shrink_n_turns = other.shrink_n_turns;
    hazard_damage = other.hazard_damage;
    constrictor = other.constrictor;
    laser_enabled = other.laser_enabled;
    laser_body_damage = other.laser_body_damage;
    laser_head_damage = other.laser_head_damage;
}

GameState::~GameState(){
    food.clear();
    food_spawn_turns.clear();
    while(not snakes.empty()){
        Snake* s = snakes.front();
        delete s;
        snakes.pop_front();
    }
    snakes.clear();
    hazards.clear();
    lasers.clear();
}

GameState& GameState::operator=(const GameState& other){
    turn = other.turn;
    w = other.w;
    h = other.h;
    num_snakes = other.num_snakes;
    min_food = other.min_food;
    food_spawn_chance = other.food_spawn_chance;
    food.clear();
    food = other.food;
    food_spawn_turns.clear();
    food_spawn_turns = other.food_spawn_turns;
    deque<Snake*> temp_q;
    for (Snake* s : other.snakes){
        auto* temp_s = new Snake(*s);
        temp_q.push_back(temp_s);
    }
    while(not snakes.empty()){
        Snake* s = snakes.front();
        delete s;
        snakes.pop_front();
    }
    snakes.clear();
    snakes = temp_q;
    wrapped = other.wrapped;
    royale = other.royale;
    shrink_n_turns = other.shrink_n_turns;
    hazard_damage = other.hazard_damage;
    hazards = other.hazards;
    constrictor = other.constrictor;
    laser_enabled = other.laser_enabled;
    laser_body_damage = other.laser_body_damage;
    laser_head_damage = other.laser_head_damage;
    lasers = other.lasers;
    rng = other.rng;
    rng_royale = other.rng_royale;
    return *this;
}

GameState* init(
        int w,
        int h,
        int num_snakes,
        int min_food,
        int food_spawn_chance,
        int init_turns_played,
        bool spawn_snakes_randomly,
        int* snake_body_lengths,
        int max_body_length,
        int* snake_bodies,
        int num_init_food,  // -1: spawn randomly, -2: no food
        int* food_spawns,
        int* food_spawn_turn_values,
        bool* snake_alive,
        int* snake_health,
        int* snake_len,
        int* max_health,
        bool wrapped,
        bool royale,
        int shrink_n_turns,
        int hazard_damage,
        bool* init_hazards,
        bool constrictor,
        bool laser_enabled,
        int laser_body_damage,
        int laser_head_damage,
        GameState* rng_source  // the new game continues its random numbers, a copy of the templates if nullptr
){
    mt19937 rng, rng_royale;
    if (rng_source != nullptr){
        rng = rng_source->rng;
        rng_royale = rng_source->rng_royale;
    } else {
        new_game_rngs(rng, rng_royale);
    }
    // snake spawns. Returns nullptr if the snakes cannot be placed
    deque<deque<Coord>> snake_qs;
    if (spawn_snakes_randomly){
        deque<Coord> heads;
        if (not place_snakes(w, h, num_snakes, heads, rng)) return nullptr;
        for (int i = 0; i < num_snakes; i++){
            deque<Coord> q;
            q.push_back(heads[i]);
            snake_qs.push_back(q);
        }
    } else {
        snake_qs = spawn_on_pos(snake_bodies, snake_body_lengths, num_snakes, max_body_length);
    }
    //food
    list<Coord> food_list;
    list<int> food_spawn_turns_list;
    if (num_init_food == -2){
        food_list.resize(0);
    } else if (num_init_food == -1){
        vector<Coord> snake_heads;
        for (int i = 0; i < num_snakes; i++){
            snake_heads.push_back(snake_qs[i].front());
        }
        food_list = place_initial_food(w, h, num_snakes, snake_heads, rng);
        for (size_t i = 0; i < food_list.size(); i++)
            food_spawn_turns_list.push_back(init_turns_played);
    } else {
        food_list = food_on_pos(food_spawns, num_init_food);
        if (food_spawn_turn_values != nullptr) {
            for (int i = 0; i < num_init_food; i++)
                food_spawn_turns_list.push_back(food_spawn_turn_values[i]);
        } else {
            for (int i = 0; i < num_init_food; i++)
                food_spawn_turns_list.push_back(init_turns_played);
        }
    }
    //hazards
    vector<bool> init_hazard_vec(w*h, false);
    for (int i = 0; i < w*h; i++){
        init_hazard_vec[i] = init_hazards[i];
    }

    auto* state_p = new GameState(w, h, num_snakes, min_food, food_spawn_chance, init_turns_played,
                                  snake_qs, food_list, food_spawn_turns_list,
                                  snake_alive, snake_health, snake_len, max_health, wrapped,
                                  royale, shrink_n_turns, hazard_damage, init_hazard_vec,
                                  constrictor, laser_enabled, laser_body_damage, laser_head_damage);
    state_p->rng = rng;
    state_p->rng_royale = rng_royale;
    return state_p;
}


GameState* clone(GameState* state){
    auto* copy = new GameState(*state);
    // a copy has its own random numbers, like a new game
    new_game_rngs(copy->rng, copy->rng_royale);
    return copy;
}

void close(GameState* state){
    delete state;
}

void add_laser(GameState* state, int shooter, int origin_x, int origin_y, int direction, int num_cells,
               const int* cells){
    Laser laser;
    laser.shooter = shooter;
    laser.origin = Coord(origin_x, origin_y);
    laser.direction = direction;
    for (int i = 0; i < num_cells; i++){
        laser.cells.emplace_back(cells[2*i], cells[2*i+1]);
    }
    state->lasers.push_back(laser);
}

static void eliminate(GameState* state, Snake* s, int cause, int killer_id){
    s->alive = false;
    s->death_cause = cause;
    s->death_turn = state->turn;
    s->killer_id = killer_id;
}

static bool food_at(GameState* state, const Coord& c){
    for (const Coord& f: state->food){
        if (f == c) return true;
    }
    return false;
}

static void move_snakes(GameState* state, const int* actions){
    for (Snake* s : state->snakes){
        if(not s->alive) continue;
        int move = actions[s->id];
        if (move != RIGHT and move != DOWN and move != LEFT) move = UP;
        Coord new_pos = new_position(s->body.front(), move, state);
        s->body.push_front(new_pos);
        s->last_move = move;
        //remove tail if it is not stacked (start of game or food consumed in the last turn)
        if (s->length < (int) s->body.size()){
            Coord tail = s->body.back();
            s->board[tail.second * state->w + tail.first] = false;
            s->body.pop_back();
        }
    }
}

static void reduce_snake_health(GameState* state){
    for (Snake* s : state->snakes){
        if (s->alive) s->health--;
    }
}

static void maybe_damage_hazards(GameState* state){
    for (Snake* s : state->snakes){
        if (not s->alive) continue;
        Coord head = s->body.front();
        if (not in_bounds(state, head)) continue;
        if (not state->hazards[head.second * state->w + head.first]) continue;
        if (food_at(state, head)) continue;  // food protects from hazard damage
        // negative damage heals, but never above max health
        s->health -= state->hazard_damage;
        if (s->health < 0) s->health = 0;
        if (s->health > s->max_health) s->health = s->max_health;
        if (s->health <= 0) eliminate(state, s, DEATH_HAZARD, -1);
    }
}

static vector<bool> maybe_feed_snakes(GameState* state){
    vector<bool> ate(state->num_snakes, false);
    list<Coord> food_not_eaten;
    list<int> spawn_turns_not_eaten;
    auto tit = state->food_spawn_turns.begin();
    for (const Coord& f: state->food){
        bool eaten = false;
        for (Snake* s: state->snakes){
            if (not s->alive) continue;
            if (s->body.front() == f){
                s->health = s->max_health;
                s->length++;
                ate[s->id] = true;
                eaten = true;
            }
        }
        if (not eaten){
            food_not_eaten.push_back(f);
            if (tit != state->food_spawn_turns.end()) spawn_turns_not_eaten.push_back(*tit);
        }
        if (tit != state->food_spawn_turns.end()) ++tit;
    }
    state->food = food_not_eaten;
    state->food_spawn_turns = spawn_turns_not_eaten;
    return ate;
}

static void fire_lasers(GameState* state, const vector<bool>& ate){
    /**
     * Every snake which ate food in this turn shoots a laser from its head in its current direction over the full
     * board (wrapping around in wrapped mode until the origin is reached). Every snake hit (including the shooter)
     * takes damage for every cell of its body on the laser (head cells take more damage). All lasers are fired
     * simultaneously. Snakes running out of health are eliminated, attributed to the shooter with the most damage
     * (ties are broken by length, then by index).
     */
    int n = state->num_snakes;
    vector<int> shooters;
    for (Snake* s: state->snakes){
        if (s->alive and ate[s->id]) shooters.push_back(s->id);
    }
    if (shooters.empty()) return;
    vector<vector<int>> damage(n, vector<int>(n, 0));  // damage[victim][shooter]
    for (int shooter_id: shooters){
        Snake* shooter = state->snakes.at(shooter_id);
        Laser laser;
        laser.shooter = shooter_id;
        laser.origin = shooter->body.front();
        laser.direction = shooter->last_move;
        Coord p = new_position(laser.origin, laser.direction, state);
        while (in_bounds(state, p) and p != laser.origin){
            laser.cells.push_back(p);
            p = new_position(p, laser.direction, state);
        }
        for (Snake* v: state->snakes){
            if (not v->alive) continue;
            Coord head = v->body.front();
            int d = 0;
            for (const Coord& c: laser.cells){
                if (c == head){
                    d += state->laser_head_damage;
                } else if (v->board[c.second * state->w + c.first]){
                    d += state->laser_body_damage;
                }
            }
            damage[v->id][shooter_id] = d;
        }
        state->lasers.push_back(laser);
    }
    for (Snake* v: state->snakes){
        if (not v->alive) continue;
        int total = 0;
        bool hit = false;
        for (int shooter_id: shooters){
            if (damage[v->id][shooter_id] > 0){
                total += damage[v->id][shooter_id];
                hit = true;
            }
        }
        if (not hit) continue;
        v->health = std::max(v->health - total, 0);
        if (v->health <= 0){
            int best = -1;
            for (int shooter_id: shooters){
                int d = damage[v->id][shooter_id];
                if (d <= 0) continue;
                if (best == -1 or d > damage[v->id][best]
                    or (d == damage[v->id][best] and state->snakes.at(shooter_id)->length > state->snakes.at(best)->length)){
                    best = shooter_id;
                }
            }
            eliminate(state, v, DEATH_LASER, best);
        }
    }
}

struct DeathRecord {
    Snake* snake;
    int cause;     // DeathCause value
    int killer_id; // -1 if no killer
};

static void maybe_eliminate_snakes(GameState* state){
    // First, eliminate snakes that are out of health or out of bounds. These are applied immediately, such that
    // these snakes are not considered in the collision checks.
    for (Snake* s: state->snakes){
        if (not s->alive) continue;
        if (s->health <= 0){
            eliminate(state, s, DEATH_STARVATION, -1);
        } else if (not in_bounds(state, s->body.front())){
            eliminate(state, s, DEATH_WALL, -1);
        }
    }
    // In multi-collision scenarios, the elimination is attributed to the first snake in order of length (ascending)
    vector<Snake*> snakes_by_length(state->snakes.begin(), state->snakes.end());
    std::stable_sort(snakes_by_length.begin(), snakes_by_length.end(),
                     [](const Snake* a, const Snake* b){ return a->length < b->length; });
    // Next, look for collisions. They are applied after all checks, such that snakes can collide with each other.
    vector<DeathRecord> deaths;
    for (Snake* s: state->snakes){
        if (not s->alive) continue;
        Coord head = s->body.front();
        int idx = head.second * state->w + head.first;
        // self collision (the board of a snake does not contain its new head)
        if (s->board[idx]){
            deaths.push_back({s, DEATH_SELF, s->id});
            continue;
        }
        // body collisions with other snakes
        bool collided = false;
        for (Snake* other: snakes_by_length){
            if (other == s or not other->alive) continue;
            if (other->board[idx]){
                deaths.push_back({s, DEATH_BODY, other->id});
                collided = true;
                break;
            }
        }
        if (collided) continue;
        // head-to-head collisions
        for (Snake* other: snakes_by_length){
            if (other == s or not other->alive) continue;
            if (other->body.front() == head and s->length <= other->length){
                deaths.push_back({s, DEATH_HEAD, other->id});
                break;
            }
        }
    }
    for (const DeathRecord& d: deaths){
        eliminate(state, d.snake, d.cause, d.killer_id);
    }
}

static void constrictor_after_elimination(GameState* state){
    // No food on the board. All snakes have max health and grow by one segment (except if their tail is already
    // stacked, e.g. at the beginning of the game).
    state->food.clear();
    state->food_spawn_turns.clear();
    for (Snake* s: state->snakes){
        if (not s->alive) continue;
        s->health = s->max_health;
        if (s->length >= 2 and s->length <= (int) s->body.size()) s->length++;
    }
}

void maybe_update_hazards(GameState* state){
    // royale: every shrink_n_turns turns, one random side of the remaining safe area becomes hazard
    if (not state->royale) return;
    if (state->shrink_n_turns < 1) return;
    if (state->turn < state->shrink_n_turns) return;
    if (state->turn % state->shrink_n_turns != 0) return;
    //determine current boundaries of the safe area
    int min_x = state->w;
    int min_y = state->h;
    int max_x = -1;
    int max_y = -1;
    for (int x = 0; x < state->w; x++){
        for (int y = 0; y < state->h; y++){
            if (not state->hazards[y * state->w + x]){
                if (x > max_x) max_x = x;
                if (x < min_x) min_x = x;
                if (y > max_y) max_y = y;
                if (y < min_y) min_y = y;
            }
        }
    }
    if (max_x < 0) return;  // whole board is already hazard
    //determine direction for shrinking and do it
    std::uniform_int_distribution<int> dist(0, 3);
    int side = dist(state->rng_royale);
    if (side == 0){
        for (int y = 0; y < state->h; y++){
            state->hazards[y * state->w + min_x] = true;
        }
    } else if (side == 1){
        for (int y = 0; y < state->h; y++){
            state->hazards[y * state->w + max_x] = true;
        }
    } else if (side == 2){
        for (int x = 0; x < state->w; x++){
            state->hazards[min_y * state->w + x] = true;
        }
    } else {
        for (int x = 0; x < state->w; x++){
            state->hazards[max_y * state->w + x] = true;
        }
    }
}

void step(GameState* state, int* actions){
    /**
     * actions have to be ordered by the id of the snakes.
     * See https://docs.battlesnake.com/guides/game/rules
     */
    state->turn += 1;
    state->lasers.clear();
    move_snakes(state, actions);
    reduce_snake_health(state);
    maybe_damage_hazards(state);
    vector<bool> ate = maybe_feed_snakes(state);
    if (state->laser_enabled) fire_lasers(state, ate);
    maybe_eliminate_snakes(state);
    //draw new heads of live snakes
    for (Snake* s : state->snakes){
        if (s->alive){
            Coord head = s->body.front();
            s->board[head.second * state->w + head.first] = true;
        }
    }
    if (state->constrictor){
        constrictor_after_elimination(state);
    } else {
        // food is spawned after the eliminations, i.e. bodies of snakes eliminated in this turn do not block it
        maybe_spawn_food(state);
    }
    maybe_update_hazards(state);
}


void legal_actions(GameState* state, int snake_id, int* actions){
    Coord head = state->snakes.at(snake_id)->body.front();
    for(int i = 0; i < 4; i++){
        Coord new_head = new_position(head, i, state);
        //check for out of bounds
        if(not in_bounds(state, new_head)){
            actions[i] = 0;
            continue;
        }
        //body collisions
        bool collision = false;
        for (auto &s : state->snakes){
            if(not s->alive) continue;
            if(s->board[new_head.second * state->w + new_head.first]){
                //check if tail would move out of the way next round
                if(s->body.back() != new_head or s->length > (int)(s->body.size())){
                    actions[i] = 0;
                    collision = true;
                    break;
                }
            }
        }
        //check if you would die out of health
        bool is_food = food_at(state, new_head);  // if there is food, you cannot die out of health
        //if the snake has only one health and does not consume food, it dies
        int cur_health = state->snakes.at(snake_id)->health;
        if (not is_food and cur_health <= 1){
            actions[i] = 0;
            continue;
        }
        //if there is a hazard, check for death by damage
        if (not is_food and state->hazards[new_head.second * state->w + new_head.first]
                and cur_health <= state->hazard_damage + 1){
            actions[i] = 0;
            continue;
        }
        if(not collision){
            actions[i] = 1;
        }
    }
}
