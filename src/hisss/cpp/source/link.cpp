//
// Created by mahla on 24/10/2022.
//

#include <iostream>
#include "../header/battlesnake.h"
#include "../header/battlesnake_helper.h"
#include "../header/nash.h"

#if defined(_WIN32) || defined(_MSC_VER)
    #define HISSS_EXPORT __declspec(dllexport)
#else
    #define HISSS_EXPORT __attribute__((visibility("default")))
#endif

//g++ -c -fPIC link.cpp -o link.o
//g++ -shared -Wl,-soname,-liblink.so -o liblink.so link.o

extern "C" {
    HISSS_EXPORT GameState* init_cpp(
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
        int num_init_food,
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
        GameState* rng_source
    ){
        return init(
            w,
            h,
            num_snakes,
            min_food,
            food_spawn_chance,
            init_turns_played,
            spawn_snakes_randomly,
            snake_body_lengths,
            max_body_length,
            snake_bodies,
            num_init_food,
            food_spawns,
            food_spawn_turn_values,
            snake_alive,
            snake_health,
            snake_len,
            max_health,
            wrapped,
            royale,
            shrink_n_turns,
            hazard_damage,
            init_hazards,
            constrictor,
            laser_enabled,
            laser_body_damage,
            laser_head_damage,
            rng_source
        );
    }
    HISSS_EXPORT void step_cpp(GameState* state, int* actions){
        step(state, actions);
    }
    HISSS_EXPORT void str_cpp(GameState* state, char* arr){
        draw_to_arr(state, arr);
    }
    HISSS_EXPORT void custom_encode_cpp(
            GameState* state,
            float* arr,
            bool include_current_food,
            bool include_next_food,
            bool include_board,
            bool include_number_of_turns,
            bool flatten_snakes,
            int player_snake,
            bool include_snake_body_as_one_hot,
            bool include_snake_body,
            bool include_snake_head,
            bool include_snake_tail,
            bool include_snake_health,
            bool include_snake_length,
            bool centered,
            bool include_distance_map,
            bool include_area_control,
            bool include_food_distance,
            bool include_hazards,
            bool include_tail_distance,
            bool include_num_food_on_board,
            bool include_lasers,
            float fixed_food_spawn_chance,
            bool include_temperatures,
            bool single_temperature,
            const float* temperatures
    ){
        construct_custom_encoding(
                state,
                arr,
                include_current_food,
                include_next_food,
                include_board,
                include_number_of_turns,
                flatten_snakes,
                player_snake,
                include_snake_body_as_one_hot,
                include_snake_body,
                include_snake_head,
                include_snake_tail,
                include_snake_health,
                include_snake_length,
                centered,
                include_distance_map,
                include_area_control,
                include_food_distance,
                include_hazards,
                include_tail_distance,
                include_num_food_on_board,
                include_lasers,
                fixed_food_spawn_chance,
                include_temperatures,
                single_temperature,
                temperatures
            );
    }

    HISSS_EXPORT GameState* clone_cpp(GameState* state){
        return clone(state);
    }
    HISSS_EXPORT void close_cpp(GameState* state){
        close(state);
    }
    HISSS_EXPORT void actions_cpp(GameState* state, int snake_id, int* actions){
        legal_actions(state, snake_id, actions);
    }
    HISSS_EXPORT bool equals_cpp(GameState* state1, GameState* state2){
        return equals(state1, state2);
    }
    HISSS_EXPORT void alive_cpp(GameState* state, bool* arr){
        alive(state, arr);
    }
    HISSS_EXPORT void snake_length_cpp(GameState* state, int* arr){
        snake_length(state, arr);
    }
    HISSS_EXPORT int snake_body_length_cpp(GameState* state, int player){
        return snake_body_length(state, player);
    }
    HISSS_EXPORT void snake_pos_cpp(GameState* state, int player, int* arr){
        snake_pos(state, player, arr);
    }
    HISSS_EXPORT void snake_health_cpp(GameState* state, int* arr){
        snake_health(state, arr);
    }
    HISSS_EXPORT int num_food_cpp(GameState* state){
        return num_food(state);
    }
    HISSS_EXPORT void food_pos_cpp(GameState* state, int* arr){
        food_pos(state, arr);
    }
    HISSS_EXPORT void food_spawn_turns_cpp(GameState* state, int* arr){
        food_spawn_turns_fn(state, arr);
    }
    HISSS_EXPORT int turns_played_cpp(GameState* state){
        return turns_played(state);
    }
    HISSS_EXPORT void area_control_cpp(
            GameState* state,
            float* area_arr,
            int* food_dist_arr,
            int* tail_dist_arr,
            bool* reached_tail,
            bool* reached_food,
            float weight,
            float food_weight,
            float hazard_weight,
            float food_in_hazard_weight
    ){
        area_control(
                state,
                area_arr,
                food_dist_arr,
                tail_dist_arr,
                reached_tail,
                reached_food,
                weight,
                food_weight,
                hazard_weight,
                food_in_hazard_weight
        );
    }
    HISSS_EXPORT void hazards_cpp(GameState* state, bool* arr){
        hazards(state, arr);
    }

    HISSS_EXPORT int compute_nash_cpp(
            int num_player_at_turn,
            const int* num_available_actions,  //shape (num_player_at_turn,)
            const int* available_actions,  // shape (sum(num_available_actions))
            const int* joint_actions, // shape (prod(num_available_actions) * num_player)
            const double* joint_action_values, // shape (prod(num_available_actions) * num_player)
            double* result_values,  // shape (num_players)
            double* result_policies // shape (sum(num_available_actions))
    ){
        if (num_player_at_turn == 2){
            int result = compute_2p_nash(
                num_available_actions,
                available_actions,
                joint_actions,
                joint_action_values,
                result_values,
                result_policies
            );
            return result;
        } else {
            int result = compute_nash(
                num_player_at_turn,
                num_available_actions,
                available_actions,
                joint_actions,
                joint_action_values,
                result_values,
                result_policies
            );
            return result;
        }
    }

    HISSS_EXPORT int snake_elim_cause_cpp(GameState* state, int snake_id) {
        return state->snakes.at(snake_id)->death_cause;
    }
    HISSS_EXPORT int snake_elim_killer_cpp(GameState* state, int snake_id) {
        return state->snakes.at(snake_id)->killer_id;
    }
    HISSS_EXPORT int snake_elim_turn_cpp(GameState* state, int snake_id) {
        return state->snakes.at(snake_id)->death_turn;
    }
    HISSS_EXPORT void set_elim_info_cpp(GameState* state, int snake_id, int cause, int killer_id, int death_turn) {
        Snake* s = state->snakes.at(snake_id);
        s->death_cause = cause;
        s->killer_id = killer_id;
        s->death_turn = death_turn;
    }

    HISSS_EXPORT int num_lasers_cpp(GameState* state) {
        return (int) state->lasers.size();
    }
    // info = [shooter, origin_x, origin_y, direction, num_cells]
    HISSS_EXPORT void laser_info_cpp(GameState* state, int laser_idx, int* info) {
        const Laser& l = state->lasers.at(laser_idx);
        info[0] = l.shooter;
        info[1] = l.origin.first;
        info[2] = l.origin.second;
        info[3] = l.direction;
        info[4] = (int) l.cells.size();
    }
    // cells = flattened array of shape (num_cells, 2)
    HISSS_EXPORT void laser_cells_cpp(GameState* state, int laser_idx, int* cells) {
        const Laser& l = state->lasers.at(laser_idx);
        for (size_t i = 0; i < l.cells.size(); i++){
            cells[2*i] = l.cells[i].first;
            cells[2*i+1] = l.cells[i].second;
        }
    }
    HISSS_EXPORT void add_laser_cpp(GameState* state, int shooter, int origin_x, int origin_y, int direction,
                                    int num_cells, int* cells) {
        add_laser(state, shooter, origin_x, origin_y, direction, num_cells, cells);
    }

    HISSS_EXPORT void set_seed(int seed) {
        set_global_seed(seed);
    }

    HISSS_EXPORT void set_game_seed_cpp(GameState* state, int seed) {
        set_game_seed(state, seed);
    }

    HISSS_EXPORT void char_game_matrix_cpp(
            GameState* state,
            char* matrix
    ){
       char_game_matrix(state, matrix);
    }

}

