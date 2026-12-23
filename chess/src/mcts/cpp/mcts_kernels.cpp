#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>
#include <new>
#include <utility>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define MCTS_API extern "C" __declspec(dllexport)
#else
#define MCTS_API extern "C" __attribute__((visibility("default")))
#endif


namespace {

constexpr std::int32_t kApiVersion = 34;
constexpr std::int8_t kUnsolved = 2;

inline bool valid_size(std::int32_t size) noexcept {
    return size > 0;
}

template <typename T>
inline void reserve_geometric(std::vector<T>& values, const std::size_t additional) {
    const auto required = values.size() + additional;
    if (required <= values.capacity()) {
        return;
    }
    const auto current = values.capacity();
    const auto grown = current > 0
        ? current + std::max<std::size_t>(current / 2U, 1024U)
        : std::max<std::size_t>(required, 1024U);
    values.reserve(std::max(required, grown));
}

inline std::uint64_t rotate_left(const std::uint64_t value, const int shift) noexcept {
    return (value << shift) | (value >> (64 - shift));
}

inline std::uint64_t avalanche(std::uint64_t value) noexcept {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    value ^= value >> 31;
    return value;
}

inline std::uint64_t reverse_bits(std::uint64_t value) noexcept {
    value = ((value >> 1) & UINT64_C(0x5555555555555555))
        | ((value & UINT64_C(0x5555555555555555)) << 1);
    value = ((value >> 2) & UINT64_C(0x3333333333333333))
        | ((value & UINT64_C(0x3333333333333333)) << 2);
    value = ((value >> 4) & UINT64_C(0x0f0f0f0f0f0f0f0f))
        | ((value & UINT64_C(0x0f0f0f0f0f0f0f0f)) << 4);
    value = ((value >> 8) & UINT64_C(0x00ff00ff00ff00ff))
        | ((value & UINT64_C(0x00ff00ff00ff00ff)) << 8);
    value = ((value >> 16) & UINT64_C(0x0000ffff0000ffff))
        | ((value & UINT64_C(0x0000ffff0000ffff)) << 16);
    return (value >> 32) | (value << 32);
}

inline std::uint16_t float_to_half(const float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & UINT32_C(0x8000);
    const std::uint32_t mantissa = bits & UINT32_C(0x007fffff);
    const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        std::uint32_t shifted = (mantissa | UINT32_C(0x00800000)) >> (1 - exponent);
        const std::uint32_t rounding = shifted & UINT32_C(0x00001fff);
        shifted >>= 13;
        if (rounding > UINT32_C(0x00001000)
            || (rounding == UINT32_C(0x00001000) && (shifted & 1U))) {
            ++shifted;
        }
        return static_cast<std::uint16_t>(sign | shifted);
    }
    if (exponent >= 31) {
        return static_cast<std::uint16_t>(sign | UINT32_C(0x7c00));
    }
    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t rounding = mantissa & UINT32_C(0x00001fff);
    if (rounding > UINT32_C(0x00001000)
        || (rounding == UINT32_C(0x00001000) && (half_mantissa & 1U))) {
        ++half_mantissa;
        if (half_mantissa == UINT32_C(0x00000400)) {
            half_mantissa = 0;
            if (exponent + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | UINT32_C(0x7c00));
            }
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint32_t>(exponent + 1) << 10)
            );
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exponent) << 10) | half_mantissa
    );
}

constexpr std::uint64_t kFileA = UINT64_C(0x0101010101010101);
constexpr std::uint64_t kFileB = UINT64_C(0x0202020202020202);
constexpr std::uint64_t kFileG = UINT64_C(0x4040404040404040);
constexpr std::uint64_t kFileH = UINT64_C(0x8080808080808080);

inline std::uint64_t shift_squares(
    const std::uint64_t squares,
    const int rank_delta,
    const int file_delta
) noexcept {
    std::uint64_t valid_sources = squares;
    if (file_delta < 0) {
        valid_sources &= file_delta == -1 ? ~kFileA : ~(kFileA | kFileB);
    } else if (file_delta > 0) {
        valid_sources &= file_delta == 1 ? ~kFileH : ~(kFileG | kFileH);
    }
    const int offset = rank_delta * 8 + file_delta;
    return offset > 0
        ? valid_sources << offset
        : valid_sources >> -offset;
}

inline std::uint64_t leaper_attacks(
    const std::uint64_t pieces,
    const std::pair<int, int>* deltas,
    const std::size_t delta_count
) noexcept {
    std::uint64_t attacks = 0;
    for (std::size_t index = 0; index < delta_count; ++index) {
        attacks |= shift_squares(
            pieces,
            deltas[index].first,
            deltas[index].second
        );
    }
    return attacks;
}

inline std::uint64_t slider_attacks(
    const std::uint64_t sliders,
    const std::uint64_t occupancy,
    const std::pair<int, int>* directions,
    const std::size_t direction_count
) noexcept {
    std::uint64_t attacks = 0;
    for (std::size_t direction = 0; direction < direction_count; ++direction) {
        std::uint64_t ray = sliders;
        for (int distance = 0; distance < 7; ++distance) {
            ray = shift_squares(
                ray,
                directions[direction].first,
                directions[direction].second
            );
            attacks |= ray;
            ray &= ~occupancy;
        }
    }
    return attacks;
}

inline std::uint64_t piece_attacks(
    const std::uint64_t* piece_bitboards,
    const std::size_t side_offset,
    const std::uint64_t occupancy,
    const bool own_side,
    std::uint64_t& slider_attacks_out
) noexcept {
    constexpr std::array<std::pair<int, int>, 8> knight_deltas{{
        {2, 1}, {2, -1}, {1, 2}, {1, -2},
        {-1, 2}, {-1, -2}, {-2, 1}, {-2, -1},
    }};
    constexpr std::array<std::pair<int, int>, 8> king_deltas{{
        {1, 0}, {1, 1}, {0, 1}, {-1, 1},
        {-1, 0}, {-1, -1}, {0, -1}, {1, -1},
    }};
    constexpr std::array<std::pair<int, int>, 4> bishop_directions{{
        {1, 1}, {-1, 1}, {-1, -1}, {1, -1},
    }};
    constexpr std::array<std::pair<int, int>, 4> rook_directions{{
        {1, 0}, {0, 1}, {-1, 0}, {0, -1},
    }};

    const std::uint64_t pawns = piece_bitboards[side_offset];
    const int pawn_rank_delta = own_side ? 1 : -1;
    std::uint64_t attacks = leaper_attacks(
        pawns,
        std::array<std::pair<int, int>, 2>{{
            {pawn_rank_delta, -1}, {pawn_rank_delta, 1},
        }}.data(),
        2U
    );
    attacks |= leaper_attacks(
        piece_bitboards[side_offset + 1U],
        knight_deltas.data(),
        knight_deltas.size()
    );
    attacks |= leaper_attacks(
        piece_bitboards[side_offset + 5U],
        king_deltas.data(),
        king_deltas.size()
    );

    const auto bishop_attacks = slider_attacks(
        piece_bitboards[side_offset + 2U] | piece_bitboards[side_offset + 4U],
        occupancy,
        bishop_directions.data(),
        bishop_directions.size()
    );
    const auto rook_attacks = slider_attacks(
        piece_bitboards[side_offset + 3U] | piece_bitboards[side_offset + 4U],
        occupancy,
        rook_directions.data(),
        rook_directions.size()
    );
    slider_attacks_out = bishop_attacks | rook_attacks;
    return attacks | slider_attacks_out;
}

template <typename Output, typename Convert>
inline void write_v10_history_pair_planes(
    const std::uint64_t* piece_bitboards,
    const float repetition_value,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::size_t kSquares = 64U;
    constexpr std::size_t kPlanesPerFrame = 13U;
    Output* const white = output;
    Output* const black = output + kPlanesPerFrame * kSquares;
    for (std::size_t square = 0; square < kSquares; ++square) {
        const auto rotated_square = square ^ 63U;
        for (std::size_t piece = 0; piece < 6U; ++piece) {
            white[piece * kSquares + square] = convert(
                (piece_bitboards[piece] >> square) & UINT64_C(1) ? 1.0F : 0.0F
            );
            white[(piece + 6U) * kSquares + square] = convert(
                (piece_bitboards[piece + 6U] >> square) & UINT64_C(1) ? 1.0F : 0.0F
            );
            black[piece * kSquares + square] = convert(
                (piece_bitboards[piece + 6U] >> rotated_square) & UINT64_C(1) ? 1.0F : 0.0F
            );
            black[(piece + 6U) * kSquares + square] = convert(
                (piece_bitboards[piece] >> rotated_square) & UINT64_C(1) ? 1.0F : 0.0F
            );
        }
        white[12U * kSquares + square] = convert(repetition_value);
        black[12U * kSquares + square] = convert(repetition_value);
    }
}

template <typename Output, typename Convert>
inline void write_v10_history_frame_planes(
    const std::uint64_t* piece_bitboards,
    const bool black_pov,
    const float repetition_value,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::size_t kSquares = 64U;
    const std::size_t own_offset = black_pov ? 6U : 0U;
    const std::size_t opponent_offset = black_pov ? 0U : 6U;
    const std::uint64_t rotation = black_pov ? 63U : 0U;
    for (std::size_t square = 0; square < kSquares; ++square) {
        const auto source_square = static_cast<std::uint64_t>(square) ^ rotation;
        for (std::size_t piece = 0; piece < 6U; ++piece) {
            output[piece * kSquares + square] = convert(
                (piece_bitboards[own_offset + piece] >> source_square) & UINT64_C(1)
                    ? 1.0F : 0.0F
            );
            output[(piece + 6U) * kSquares + square] = convert(
                (piece_bitboards[opponent_offset + piece] >> source_square) & UINT64_C(1)
                    ? 1.0F : 0.0F
            );
        }
        output[12U * kSquares + square] = convert(repetition_value);
    }
}

inline bool compact_v10_piece_bitboards(
    const std::uint8_t* compact_board,
    std::uint64_t* piece_bitboards
) noexcept {
    if (compact_board == nullptr || piece_bitboards == nullptr) {
        return false;
    }
    std::fill(piece_bitboards, piece_bitboards + 12U, UINT64_C(0));
    for (std::size_t pair_index = 0; pair_index < 32U; ++pair_index) {
        const auto packed = compact_board[pair_index];
        const std::uint8_t piece_codes[2]{
            static_cast<std::uint8_t>((packed >> 4U) & 0x0FU),
            static_cast<std::uint8_t>(packed & 0x0FU),
        };
        for (std::size_t offset = 0; offset < 2U; ++offset) {
            const auto code = piece_codes[offset];
            if (code == 0U) {
                continue;
            }
            if (code > 12U) {
                return false;
            }
            const auto square = pair_index * 2U + offset;
            piece_bitboards[static_cast<std::size_t>(code - 1U)]
                |= UINT64_C(1) << square;
        }
    }
    if ((compact_board[32] & 0xF0U) != 0U) {
        return false;
    }
    if (compact_board[33] != 255U && compact_board[33] > 63U) {
        return false;
    }
    return true;
}

inline std::int64_t compact_v10_halfmove_clock(
    const std::uint8_t* compact_board
) noexcept {
    return (static_cast<std::int64_t>(compact_board[34]) << 8U)
        | static_cast<std::int64_t>(compact_board[35]);
}

inline std::int32_t compact_v10_en_passant_square(
    const std::uint8_t* compact_board
) noexcept {
    return compact_board[33] == 255U
        ? -1
        : static_cast<std::int32_t>(compact_board[33]);
}

inline std::uint64_t king_attacks_from(const std::uint64_t king) noexcept {
    constexpr std::array<std::pair<int, int>, 8> deltas{{
        {1, 0}, {1, 1}, {0, 1}, {-1, 1},
        {-1, 0}, {-1, -1}, {0, -1}, {1, -1},
    }};
    return leaper_attacks(king, deltas.data(), deltas.size());
}

inline std::uint64_t knight_attacks_from(const std::uint64_t king) noexcept {
    constexpr std::array<std::pair<int, int>, 8> deltas{{
        {2, 1}, {2, -1}, {1, 2}, {1, -2},
        {-1, 2}, {-1, -2}, {-2, 1}, {-2, -1},
    }};
    return leaper_attacks(king, deltas.data(), deltas.size());
}

inline std::uint64_t checker_sources(
    const std::uint64_t* pieces,
    const std::size_t attacker_offset,
    const std::uint64_t king,
    const bool attacker_is_white,
    const std::uint64_t occupancy
) noexcept {
    if (king == 0U) {
        return 0U;
    }
    constexpr std::array<std::pair<int, int>, 4> bishop_directions{{
        {1, 1}, {-1, 1}, {-1, -1}, {1, -1},
    }};
    constexpr std::array<std::pair<int, int>, 4> rook_directions{{
        {1, 0}, {0, 1}, {-1, 0}, {0, -1},
    }};
    // Pawn attacks are reversed from the target king square to locate sources.
    const int pawn_rank_delta = attacker_is_white ? -1 : 1;
    std::uint64_t sources = pieces[attacker_offset]
        & leaper_attacks(
            king,
            std::array<std::pair<int, int>, 2>{{
                {pawn_rank_delta, -1}, {pawn_rank_delta, 1},
            }}.data(),
            2U
        );
    sources |= pieces[attacker_offset + 1U] & knight_attacks_from(king);
    sources |= pieces[attacker_offset + 5U] & king_attacks_from(king);
    const auto bishop_rays = slider_attacks(
        king, occupancy, bishop_directions.data(), bishop_directions.size()
    );
    const auto rook_rays = slider_attacks(
        king, occupancy, rook_directions.data(), rook_directions.size()
    );
    sources |= (pieces[attacker_offset + 2U] | pieces[attacker_offset + 4U])
        & bishop_rays;
    sources |= (pieces[attacker_offset + 3U] | pieces[attacker_offset + 4U])
        & rook_rays;
    return sources;
}

inline unsigned int popcount_u64(std::uint64_t value) noexcept {
    unsigned int count = 0U;
    while (value != 0U) {
        value &= value - 1U;
        ++count;
    }
    return count;
}

struct V10CurrentFeatures {
    std::uint64_t occupancy[2]{};
    std::uint64_t attacks[2]{};
    std::uint64_t sliders[2]{};
    // [white king checked by black, black king checked by white]
    std::uint64_t checkers[2]{};
    float material[2][5]{};
};

inline V10CurrentFeatures compute_v10_current_features(
    const std::uint64_t* pieces
) noexcept {
    V10CurrentFeatures result{};
    for (std::size_t side = 0; side < 2U; ++side) {
        for (std::size_t piece = 0; piece < 6U; ++piece) {
            result.occupancy[side] |= pieces[side * 6U + piece];
        }
    }
    const auto occupancy = result.occupancy[0] | result.occupancy[1];
    result.attacks[0] = piece_attacks(pieces, 0U, occupancy, true, result.sliders[0]);
    result.attacks[1] = piece_attacks(pieces, 6U, occupancy, false, result.sliders[1]);
    result.checkers[0] = checker_sources(
        pieces, 6U, pieces[5], false, occupancy
    );
    result.checkers[1] = checker_sources(
        pieces, 0U, pieces[11], true, occupancy
    );
    for (std::size_t piece = 0; piece < 5U; ++piece) {
        const float white = static_cast<float>(popcount_u64(pieces[piece]));
        const float black = static_cast<float>(popcount_u64(pieces[piece + 6U]));
        result.material[0][piece] = (white - black) * (1.0F / 16.0F);
        result.material[1][piece] = -result.material[0][piece];
    }
    return result;
}

template <typename Output, typename Convert>
inline void write_v10_current_pov(
    const std::uint64_t* pieces,
    const V10CurrentFeatures& features,
    const bool black_pov,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::size_t kSquares = 64U;
    const std::size_t own = black_pov ? 1U : 0U;
    const std::size_t opponent = 1U - own;
    const std::uint64_t source_rotation = black_pov ? 63U : 0U;
    const std::size_t own_offset = own * 6U;
    const std::size_t opponent_offset = opponent * 6U;
    for (std::size_t square = 0; square < kSquares; ++square) {
        const auto source_square = static_cast<std::uint64_t>(square) ^ source_rotation;
        for (std::size_t piece = 0; piece < 6U; ++piece) {
            output[piece * kSquares + square] = convert(
                (pieces[own_offset + piece] >> source_square) & 1U ? 1.0F : 0.0F
            );
            output[(piece + 6U) * kSquares + square] = convert(
                (pieces[opponent_offset + piece] >> source_square) & 1U ? 1.0F : 0.0F
            );
        }
    }
    const std::array<std::uint64_t, 7> masks{{
        features.attacks[own], features.attacks[opponent],
        features.sliders[own], features.sliders[opponent],
        features.occupancy[own], features.occupancy[opponent],
        features.checkers[black_pov ? 1U : 0U],
    }};
    for (std::size_t plane = 0; plane < masks.size(); ++plane) {
        Output* destination = output + (20U + plane) * kSquares;
        for (std::size_t square = 0; square < kSquares; ++square) {
            const auto source_square = static_cast<std::uint64_t>(square) ^ source_rotation;
            destination[square] = convert((masks[plane] >> source_square) & 1U ? 1.0F : 0.0F);
        }
    }
    for (std::size_t piece = 0; piece < 5U; ++piece) {
        const Output value = convert(features.material[own][piece]);
        Output* destination = output + (27U + piece) * kSquares;
        std::fill(destination, destination + kSquares, value);
    }
}

template <typename Output, typename Convert>
inline void write_v10_current_metadata(
    const bool black_pov,
    const std::uint8_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::size_t kSquares = 64U;
    std::fill(output + 12U * kSquares, output + 13U * kSquares, convert(repetition_value));

    const std::uint8_t own_kingside = black_pov ? 0x02U : 0x08U;
    const std::uint8_t own_queenside = black_pov ? 0x01U : 0x04U;
    const std::uint8_t opponent_kingside = black_pov ? 0x08U : 0x02U;
    const std::uint8_t opponent_queenside = black_pov ? 0x04U : 0x01U;
    const std::array<float, 4> rights{{
        (castling_flags & own_kingside) != 0U ? 1.0F : 0.0F,
        (castling_flags & own_queenside) != 0U ? 1.0F : 0.0F,
        (castling_flags & opponent_kingside) != 0U ? 1.0F : 0.0F,
        (castling_flags & opponent_queenside) != 0U ? 1.0F : 0.0F,
    }};
    for (std::size_t index = 0; index < rights.size(); ++index) {
        Output* const plane = output + (13U + index) * kSquares;
        std::fill(plane, plane + kSquares, convert(rights[index]));
    }

    Output* const en_passant = output + 17U * kSquares;
    std::fill(en_passant, en_passant + kSquares, convert(0.0F));
    if (en_passant_square >= 0) {
        const std::uint32_t oriented_square = static_cast<std::uint32_t>(en_passant_square)
            ^ (black_pov ? 63U : 0U);
        en_passant[oriented_square] = convert(1.0F);
    }

    const auto clipped_halfmove = std::min<std::int64_t>(halfmove_clock, 150);
    const Output halfmove_value = convert(static_cast<float>(clipped_halfmove) / 150.0F);
    std::fill(output + 18U * kSquares, output + 19U * kSquares, halfmove_value);
    std::fill(output + 19U * kSquares, output + 20U * kSquares, convert(1.0F));
}

template <typename Output, typename Convert>
inline void write_v10_current_planes(
    const std::uint64_t* pieces,
    const bool black_to_move,
    const std::uint8_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    Output* output,
    Convert convert
) noexcept {
    const auto features = compute_v10_current_features(pieces);
    write_v10_current_pov(pieces, features, black_to_move, output, convert);
    write_v10_current_metadata(
        black_to_move,
        castling_flags,
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
        convert
    );
}

template <typename Output, typename Convert>
inline void write_v10_current_pair_planes(
    const std::uint64_t* pieces,
    const std::uint8_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    Output* output,
    Convert convert
) noexcept {
    const auto features = compute_v10_current_features(pieces);
    write_v10_current_pov(pieces, features, false, output, convert);
    write_v10_current_pov(pieces, features, true, output + 32U * 64U, convert);
    write_v10_current_metadata(
        false, castling_flags, en_passant_square, halfmove_clock, repetition_value,
        output, convert
    );
    write_v10_current_metadata(
        true, castling_flags, en_passant_square, halfmove_clock, repetition_value,
        output + 32U * 64U, convert
    );
}

inline bool valid_az_policy_index(const std::int32_t index) noexcept {
    constexpr std::array<std::pair<std::int32_t, std::int32_t>, 8> queen_directions{{
        {1, 0}, {1, 1}, {0, 1}, {-1, 1},
        {-1, 0}, {-1, -1}, {0, -1}, {1, -1},
    }};
    constexpr std::array<std::pair<std::int32_t, std::int32_t>, 8> knight_deltas{{
        {2, 1}, {1, 2}, {-1, 2}, {-2, 1},
        {-2, -1}, {-1, -2}, {1, -2}, {2, -1},
    }};
    constexpr std::array<std::int32_t, 3> underpromotion_dc{{-1, 0, 1}};
    const std::int32_t from_square = index / 73;
    const std::int32_t plane = index % 73;
    const std::int32_t from_row = from_square / 8;
    const std::int32_t from_col = from_square % 8;
    std::int32_t to_row = from_row;
    std::int32_t to_col = from_col;
    if (plane < 56) {
        const auto direction = queen_directions[static_cast<std::size_t>(plane / 7)];
        const std::int32_t distance = (plane % 7) + 1;
        to_row += direction.first * distance;
        to_col += direction.second * distance;
    } else if (plane < 64) {
        const auto delta = knight_deltas[static_cast<std::size_t>(plane - 56)];
        to_row += delta.first;
        to_col += delta.second;
    } else {
        if (from_row != 6) {
            return false;
        }
        to_row += 1;
        to_col += underpromotion_dc[static_cast<std::size_t>((plane - 64) % 3)];
    }
    return to_row >= 0 && to_row < 8 && to_col >= 0 && to_col < 8;
}

const std::array<std::int16_t, 64 * 73>& az_to_policy_table() noexcept {
    static const auto table = [] {
        std::array<std::int16_t, 64 * 73> values{};
        values.fill(-1);
        std::int16_t compact_index = 0;
        for (std::int32_t az_index = 0; az_index < 64 * 73; ++az_index) {
            if (valid_az_policy_index(az_index)) {
                values[static_cast<std::size_t>(az_index)] = compact_index++;
            }
        }
        return values;
    }();
    return table;
}

inline std::int32_t move_hash_to_az_index(
    const std::int64_t move_hash,
    const bool black_to_move
) noexcept {
    std::int32_t from_square = static_cast<std::int32_t>((move_hash >> 16) & 0xff);
    std::int32_t to_square = static_cast<std::int32_t>((move_hash >> 8) & 0xff);
    const std::int32_t promotion = static_cast<std::int32_t>(move_hash & 0xff);
    if (black_to_move) {
        from_square ^= 63;
        to_square ^= 63;
    }
    const std::int32_t from_row = from_square / 8;
    const std::int32_t from_col = from_square % 8;
    const std::int32_t to_row = to_square / 8;
    const std::int32_t to_col = to_square % 8;
    const std::int32_t dr = to_row - from_row;
    const std::int32_t dc = to_col - from_col;

    std::int32_t plane = -1;
    if (promotion >= 4 && promotion <= 6) {
        if (dr != 1 || dc < -1 || dc > 1) {
            return -1;
        }
        plane = 64 + (promotion - 4) * 3 + (dc + 1);
    } else {
        constexpr std::array<std::pair<std::int32_t, std::int32_t>, 8> queen_directions{{
            {1, 0}, {1, 1}, {0, 1}, {-1, 1},
            {-1, 0}, {-1, -1}, {0, -1}, {1, -1},
        }};
        const std::int32_t abs_dr = std::abs(dr);
        const std::int32_t abs_dc = std::abs(dc);
        if ((dr == 0 || dc == 0 || abs_dr == abs_dc) && (dr != 0 || dc != 0)) {
            const std::int32_t distance = std::max(abs_dr, abs_dc);
            const std::int32_t step_row = dr == 0 ? 0 : (dr > 0 ? 1 : -1);
            const std::int32_t step_col = dc == 0 ? 0 : (dc > 0 ? 1 : -1);
            for (std::int32_t direction_idx = 0; direction_idx < 8; ++direction_idx) {
                if (queen_directions[static_cast<std::size_t>(direction_idx)]
                    == std::pair<std::int32_t, std::int32_t>{step_row, step_col}) {
                    plane = direction_idx * 7 + (distance - 1);
                    break;
                }
            }
        }
        if (plane < 0) {
            constexpr std::array<std::pair<std::int32_t, std::int32_t>, 8> knight_deltas{{
                {2, 1}, {1, 2}, {-1, 2}, {-2, 1},
                {-2, -1}, {-1, -2}, {1, -2}, {2, -1},
            }};
            for (std::int32_t knight_idx = 0; knight_idx < 8; ++knight_idx) {
                if (knight_deltas[static_cast<std::size_t>(knight_idx)]
                    == std::pair<std::int32_t, std::int32_t>{dr, dc}) {
                    plane = 56 + knight_idx;
                    break;
                }
            }
        }
    }
    return plane < 0 ? -1 : from_square * 73 + plane;
}

template <typename Output, typename Convert>
inline void encode_board_planes_batch(
    const std::uint64_t* piece_masks,
    const std::uint8_t* black_to_move,
    const std::uint64_t* castling_masks,
    const std::uint64_t* en_passant_masks,
    const float* halfmove_values,
    const float* fullmove_values,
    const std::int32_t batch_size,
    const std::int64_t output_stride,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::int32_t planes = 16;
    constexpr std::int32_t squares = 64;
    const Output zero = convert(0.0F);
    const Output one = convert(1.0F);
    for (std::int32_t row = 0; row < batch_size; ++row) {
        Output* destination = output + static_cast<std::size_t>(row) * output_stride;
        std::fill(destination, destination + planes * squares, zero);
        const bool flip = black_to_move[row] != 0;
        for (std::int32_t plane = 0; plane < 12; ++plane) {
            const std::int32_t source_plane = flip
                ? (plane < 6 ? plane + 6 : plane - 6)
                : plane;
            std::uint64_t mask = piece_masks[
                static_cast<std::size_t>(row) * 12 + source_plane
            ];
            if (flip) {
                mask = reverse_bits(mask);
            }
            Output* plane_output = destination + plane * squares;
            while (mask != 0) {
                const auto square = static_cast<std::int32_t>(__builtin_ctzll(mask));
                plane_output[square] = one;
                mask &= mask - 1;
            }
        }
        for (const auto metadata : {
            std::pair<std::int32_t, std::uint64_t>{12, castling_masks[row]},
            std::pair<std::int32_t, std::uint64_t>{13, en_passant_masks[row]},
        }) {
            std::uint64_t mask = flip ? reverse_bits(metadata.second) : metadata.second;
            Output* plane_output = destination + metadata.first * squares;
            while (mask != 0) {
                const auto square = static_cast<std::int32_t>(__builtin_ctzll(mask));
                plane_output[square] = one;
                mask &= mask - 1;
            }
        }
        std::fill(
            destination + 14 * squares,
            destination + 15 * squares,
            convert(halfmove_values[row])
        );
        std::fill(
            destination + 15 * squares,
            destination + 16 * squares,
            convert(fullmove_values[row])
        );
    }
}

inline void hash_bytes(
    const std::uint8_t* data,
    const std::size_t size,
    std::uint64_t& first,
    std::uint64_t& second
) noexcept {
    constexpr std::uint64_t prime1 = UINT64_C(0x9e3779b185ebca87);
    constexpr std::uint64_t prime2 = UINT64_C(0xc2b2ae3d27d4eb4f);
    std::size_t offset = 0;
    while (offset + sizeof(std::uint64_t) <= size) {
        std::uint64_t word;
        std::memcpy(&word, data + offset, sizeof(word));
        first = rotate_left(first ^ (word * prime1), 29) * prime2;
        second = rotate_left(second + (word ^ prime2), 31) * prime1;
        offset += sizeof(word);
    }
    if (offset < size) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, data + offset, size - offset);
        first = rotate_left(first ^ (tail * prime1), 29) * prime2;
        second = rotate_left(second + (tail ^ prime2), 31) * prime1;
    }
}

inline void apply_virtual_visit(
    const std::int32_t selected,
    std::int32_t* visit_counts,
    float* total_counts,
    std::int16_t* virtual_losses
) noexcept {
    const auto virtual_loss = static_cast<std::int16_t>(virtual_losses[selected] + 1);
    virtual_losses[selected] = virtual_loss;
    total_counts[selected] = static_cast<float>(visit_counts[selected] + virtual_loss);
}

struct NativeEdge {
    float prior = 0.0F;
    std::int32_t visits = 0;
    float value_sum = 0.0F;
    std::int16_t virtual_loss = 0;
    std::int32_t child = -1;
};

struct NativeNode {
    std::int32_t parent = -1;
    std::int32_t parent_edge = -1;
    std::int32_t edge_begin = -1;
    std::int32_t edge_count = 0;
    double raw_value = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t tree_id = 0;
    std::int32_t root_visits = 0;
    double root_value_sum = 0.0;
    std::int32_t root_virtual_loss = 0;
    // Exact WDL proof from the side-to-move perspective; 2 means unknown.
    std::int8_t solved_value = kUnsolved;
    std::vector<double> completed_q_cache;
    // Float32-rounded improved policy, then immutable log priors. Allocate
    // both together only for nodes actually traversed as interior nodes.
    // It depends on the same backed-up statistics as completed_q_cache, but
    // not on virtual visits, which only affect the final count-share term.
    std::vector<double> improved_policy_cache;
    bool expanded = false;
    bool has_solved_child = false;
    bool completed_q_cache_valid = false;
    bool improved_policy_cache_valid = false;
};

struct RootSelectionState {
    std::vector<double> initial_visits;
    std::vector<double> pass_initial_visits;
    // Per-search normalized log-prior + sampled Gumbel, rebuilt from current
    // priors/noise in configure_root and reused across root selections.
    std::vector<double> root_base_scores;
    std::vector<std::int32_t> sequence;
    double pass_initial_total = 0.0;
    bool q_scale_total_visits = false;
    bool configured = false;
};

struct PendingSelection {
    std::int32_t path_begin = 0;
    std::int32_t path_count = 0;
    bool active = true;
};

struct NativeForest {
    double c_visit = 100.0;
    double c_scale = 0.10;
    double q_scale_visit_knee = 256.0;
    double q_scale_visit_exponent = 1.0;
    double q_range_floor = 0.25;
    double q_confidence_visits = 0.0;
    bool use_mixed_value = true;
    std::vector<NativeNode> nodes;
    std::vector<NativeEdge> edges;
    // Only configured roots need a Gumbel schedule, never every leaf.
    std::unordered_map<std::int32_t, RootSelectionState> root_states;
    std::vector<PendingSelection> selections;
    std::vector<std::int32_t> selection_paths;
    std::vector<double> improved_policy;
};

inline double gumbel_q_scale(
    const double c_visit,
    const double c_scale,
    const double max_visits,
    const double visit_knee,
    const double visit_exponent
) noexcept {
    const double visits = std::max(0.0, max_visits);
    double effective_visits = visits;
    if (visits > visit_knee && visit_exponent < 1.0) {
        effective_visits = visit_knee * std::pow(visits / visit_knee, visit_exponent);
    }
    return (c_visit + effective_visits) * c_scale;
}

inline double gumbel_q_scale(const NativeForest& forest, const double max_visits) noexcept {
    return gumbel_q_scale(
        forest.c_visit,
        forest.c_scale,
        max_visits,
        forest.q_scale_visit_knee,
        forest.q_scale_visit_exponent
    );
}

inline bool valid_node(const NativeForest& forest, const std::int32_t node_id) noexcept {
    return node_id >= 0 && static_cast<std::size_t>(node_id) < forest.nodes.size();
}

inline bool valid_edge_span(const NativeForest& forest, const NativeNode& node) noexcept;
inline const NativeEdge* node_edges(
    const NativeForest& forest,
    const NativeNode& node
) noexcept;

inline std::int8_t action_proof(
    const NativeForest& forest,
    const NativeEdge& edge
) noexcept {
    if (!valid_node(forest, edge.child)) {
        return kUnsolved;
    }
    const auto child_value = forest.nodes[static_cast<std::size_t>(edge.child)].solved_value;
    return child_value >= -1 && child_value <= 1
        ? static_cast<std::int8_t>(-child_value)
        : kUnsolved;
}

inline std::int8_t derive_node_proof(
    const NativeForest& forest,
    const NativeNode& node
) noexcept {
    if (node.edge_count <= 0 || !valid_edge_span(forest, node)) {
        return kUnsolved;
    }
    const auto* edges = node_edges(forest, node);
    if (edges == nullptr) {
        return kUnsolved;
    }
    bool all_solved = true;
    std::int8_t best_action = -1;
    for (std::int32_t index = 0; index < node.edge_count; ++index) {
        const auto value = action_proof(forest, edges[index]);
        if (value == 1) {
            // A single child loss proves a win for this side to move.
            return 1;
        }
        if (value == kUnsolved) {
            all_solved = false;
        } else {
            best_action = std::max(best_action, value);
        }
    }
    return all_solved ? best_action : kUnsolved;
}

inline std::int32_t select_best_proven_action(
    const NativeForest& forest,
    const NativeNode& node
) noexcept {
    const auto* edges = node_edges(forest, node);
    if (edges == nullptr) {
        return -1;
    }
    // A promoted tablebase leaf can have an exact WDL before any of its
    // actions has been proved. Keep searching until a matching action exists.
    for (std::int32_t index = 0; index < node.edge_count; ++index) {
        if (action_proof(forest, edges[index]) == node.solved_value) {
            return index;
        }
    }
    return -1;
}

inline bool valid_edge_span(const NativeForest& forest, const NativeNode& node) noexcept {
    if (node.edge_count < 0) {
        return false;
    }
    if (node.edge_count == 0) {
        return node.edge_begin < 0 ||
               static_cast<std::size_t>(node.edge_begin) <= forest.edges.size();
    }
    if (node.edge_begin < 0) {
        return false;
    }
    const auto begin = static_cast<std::size_t>(node.edge_begin);
    const auto count = static_cast<std::size_t>(node.edge_count);
    return begin <= forest.edges.size() && count <= forest.edges.size() - begin;
}

inline bool valid_parent_link(
    const NativeForest& forest,
    const NativeNode& node
) noexcept {
    if (node.parent < 0) {
        return true;
    }
    if (!valid_node(forest, node.parent)) {
        return false;
    }
    const auto& parent = forest.nodes[static_cast<std::size_t>(node.parent)];
    return valid_edge_span(forest, parent) &&
           node.parent_edge >= 0 && node.parent_edge < parent.edge_count;
}

inline NativeEdge* node_edges(NativeForest& forest, const NativeNode& node) noexcept {
    if (node.edge_count <= 0 || !valid_edge_span(forest, node)) {
        return nullptr;
    }
    return forest.edges.data() + node.edge_begin;
}

inline const NativeEdge* node_edges(
    const NativeForest& forest,
    const NativeNode& node
) noexcept {
    if (node.edge_count <= 0 || !valid_edge_span(forest, node)) {
        return nullptr;
    }
    return forest.edges.data() + node.edge_begin;
}

inline double node_value_sum(const NativeForest& forest, const NativeNode& node) noexcept {
    if (node.parent >= 0 && valid_parent_link(forest, node)) {
        const auto& parent = forest.nodes[static_cast<std::size_t>(node.parent)];
        if (node.parent_edge >= 0 && node.parent_edge < parent.edge_count) {
            return static_cast<double>(
                forest.edges[static_cast<std::size_t>(parent.edge_begin + node.parent_edge)].value_sum
            );
        }
    }
    return node.root_value_sum;
}

inline std::int32_t node_visits(
    const NativeForest& forest,
    const NativeNode& node
) noexcept {
    if (node.parent >= 0 && valid_parent_link(forest, node)) {
        const auto& parent = forest.nodes[static_cast<std::size_t>(node.parent)];
        if (node.parent_edge >= 0 && node.parent_edge < parent.edge_count) {
            return forest.edges[
                static_cast<std::size_t>(parent.edge_begin + node.parent_edge)
            ].visits;
        }
    }
    return node.root_visits;
}

// Shared by tree traversal, final selection, feedback and policy improvement.
// Confidence uses completed edge visits only. Virtual reservations are not evidence.
template <class VisitsAt, class SumAt, class PriorAt>
inline void normalize_completed_q(
    std::int32_t count, double raw_value, bool use_mixed_value,
    double q_range_floor, double q_confidence_visits, double* completed_q,
    VisitsAt visits_at, SumAt sum_at, PriorAt prior_at, const double* evidence = nullptr,
    bool normalize = true
) noexcept {
    raw_value = std::clamp(raw_value, -1.0, 1.0);

    double visit_sum = 0.0;
    double visited_prior_sum = 0.0;
    double weighted_q_sum = 0.0;
    bool any_visited = false;
    const double tiny = std::numeric_limits<double>::min();
    for (std::int32_t index = 0; index < count; ++index) {
        const auto visits = visits_at(index);
        if (visits > 0) {
            any_visited = true;
            const double q = -static_cast<double>(sum_at(index)) /
                             static_cast<double>(visits);
            completed_q[static_cast<std::size_t>(index)] = q;
            visit_sum += static_cast<double>(visits);
            const double prior = std::max(static_cast<double>(prior_at(index)), tiny);
            visited_prior_sum += prior;
            weighted_q_sum += prior * q;
        }
    }

    double completion = raw_value;
    if (use_mixed_value && any_visited && visit_sum > 0.0 && visited_prior_sum > 0.0) {
        const double weighted_q = weighted_q_sum / visited_prior_sum;
        completion = (raw_value + visit_sum * weighted_q) / (visit_sum + 1.0);
    }
    double q_min = std::numeric_limits<double>::infinity();
    double q_max = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < count; ++index) {
        auto& q = completed_q[static_cast<std::size_t>(index)];
        if (visits_at(index) <= 0) {
            q = completion;
        }
        q_min = std::min(q_min, q);
        q_max = std::max(q_max, q);
    }
    if (!normalize) return;
    const double range = q_max - q_min;
    if (range > 1.0e-8) {
        const double denominator = std::max(range, q_range_floor);
        // Keep the original range: renormalizing after shrinkage would
        // cancel the effect when every candidate has the same visit count.
        for (std::int32_t index = 0; index < count; ++index) {
            auto& q = completed_q[index];
            if (q_confidence_visits > 0.0) {
                const double visits = static_cast<double>(visits_at(index));
                double n = visits;
                if (evidence != nullptr && visits > 0) {
                    // Training only. Distinct evaluated nodes are a support proxy,
                    // not independent samples. Old visits have no leaf identities.
                    const double* row = evidence + 4 * index;
                    const double inherited = std::clamp(row[1], 0.0, visits);
                    const double fresh = std::clamp(row[0], 0.0, visits - inherited);
                    n = fresh + std::min(inherited, fresh + 1.0);
                    // Compare disjoint blocks, never a prefix against its own mean.
                    const double first = row[2], last = visits - first;
                    if (first >= 2.0 && last >= 2.0) {
                        const double drift = row[3] / first -
                            (static_cast<double>(sum_at(index)) - row[3]) / last;
                        const double relative = drift / std::max(1.0e-6, q_range_floor);
                        n /= 1.0 + relative * relative;
                    }
                }
                q = completion + (q - completion) * (n / (n + q_confidence_visits));
            }
            q = (q - q_min) / denominator;
        }
    } else {
        std::fill(completed_q, completed_q + count, 0.0);
    }
}

inline const std::vector<double>& compute_completed_q(
    NativeForest& forest,
    const std::int32_t node_id
) {
    auto& node = forest.nodes[static_cast<std::size_t>(node_id)];
    const auto* edges = node_edges(forest, node);
    const auto count = node.edge_count;
    auto& completed_q = node.completed_q_cache;
    if (node.completed_q_cache_valid &&
        completed_q.size() == static_cast<std::size_t>(count)) {
        return completed_q;
    }
    completed_q.resize(static_cast<std::size_t>(count));
    if (edges == nullptr || count <= 0) {
        node.completed_q_cache_valid = true;
        return completed_q;
    }

    double raw_value = node.raw_value;
    if (!std::isfinite(raw_value)) {
        const auto visits = node_visits(forest, node);
        raw_value = visits > 0 ? node_value_sum(forest, node) / static_cast<double>(visits) : 0.0;
    }
    normalize_completed_q(
        count, raw_value, forest.use_mixed_value, forest.q_range_floor,
        forest.q_confidence_visits, completed_q.data(),
        [edges](int i) { return edges[i].visits; },
        [edges](int i) { return edges[i].value_sum; },
        [edges](int i) { return edges[i].prior; }
    );
    node.completed_q_cache_valid = true;
    return completed_q;
}

inline std::int32_t select_interior(
    NativeForest& forest,
    const std::int32_t node_id
) {
    auto& node = forest.nodes[static_cast<std::size_t>(node_id)];
    auto* edges = node_edges(forest, node);
    const auto count = node.edge_count;
    if (edges == nullptr || count <= 0) {
        return -1;
    }
    if (node.solved_value != kUnsolved) {
        const auto proven = select_best_proven_action(forest, node);
        if (proven >= 0) {
            return proven;
        }
    }
    if (count == 1) {
        return 0;
    }
    const auto& completed_q = compute_completed_q(forest, node_id);
    auto& improved_policy = node.improved_policy_cache;
    const auto width = static_cast<std::size_t>(count);
    if (improved_policy.size() != 2 * width) {
        improved_policy.resize(2 * width);
        for (std::size_t i = 0; i < width; ++i) {
            improved_policy[width + i] = std::log(std::max(
                static_cast<double>(edges[i].prior), std::numeric_limits<double>::min()
            ));
        }
        node.improved_policy_cache_valid = false;
    }
    if (!node.improved_policy_cache_valid) {
        std::int32_t max_visits = 0;
        for (std::int32_t index = 0; index < count; ++index) {
            max_visits = std::max(max_visits, edges[index].visits);
        }
        const double scale = gumbel_q_scale(forest, static_cast<double>(max_visits));
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::int32_t index = 0; index < count; ++index) {
            const float q_score = static_cast<float>(
                completed_q[static_cast<std::size_t>(index)] * scale
            );
            const double logit = improved_policy[width + index] + static_cast<double>(q_score);
            improved_policy[static_cast<std::size_t>(index)] = logit;
            maximum = std::max(maximum, logit);
        }
        double probability_total = 0.0;
        for (std::int32_t index = 0; index < count; ++index) {
            const double probability = std::exp(
                improved_policy[static_cast<std::size_t>(index)] - maximum
            );
            improved_policy[static_cast<std::size_t>(index)] = probability;
            probability_total += probability;
        }
        for (std::int32_t index = 0; index < count; ++index) {
            auto& probability = improved_policy[static_cast<std::size_t>(index)];
            // Cache the exact float32-rounded value used by the old selector.
            probability = probability_total > 0.0
                ? static_cast<double>(static_cast<float>(probability / probability_total))
                : static_cast<double>(edges[index].prior);
        }
        node.improved_policy_cache_valid = true;
    }
    double total_count_sum = 0.0;
    for (std::int32_t index = 0; index < count; ++index) {
        total_count_sum += static_cast<double>(
            edges[index].visits + edges[index].virtual_loss
        );
    }
    std::int32_t selected = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < count; ++index) {
        // A draw is a real defensive resource. Forcing every visit down
        // unproved alternatives can make a drawable node look lost. A
        // selected solved child returns its exact WDL without neural inference.
        if (node.has_solved_child && action_proof(forest, edges[index]) == -1) {
            continue;
        }
        const double probability = improved_policy[static_cast<std::size_t>(index)];
        const double count_share = static_cast<double>(
            edges[index].visits + edges[index].virtual_loss
        ) / (1.0 + total_count_sum);
        const double score = probability - count_share;
        if (score > best_score) {
            best_score = score;
            selected = index;
        }
    }
    return selected;
}

inline std::int32_t select_root(
    NativeForest& forest,
    const std::int32_t node_id,
    const RootSelectionState& state
) {
    const auto& node = forest.nodes[static_cast<std::size_t>(node_id)];
    auto* edges = node_edges(forest, node);
    const auto count = node.edge_count;
    if (edges == nullptr || count <= 0) {
        return -1;
    }
    if (node.solved_value != kUnsolved) {
        const auto proven = select_best_proven_action(forest, node);
        if (proven >= 0) {
            return proven;
        }
    }
    if (count == 1) {
        return 0;
    }
    const auto& completed_q = compute_completed_q(forest, node_id);
    double total_count_sum = 0.0;
    for (std::int32_t index = 0; index < count; ++index) {
        total_count_sum += static_cast<double>(
            edges[index].visits + edges[index].virtual_loss
        );
    }
    const auto simulation_index = std::max<std::int64_t>(
        0,
        static_cast<std::int64_t>(std::llround(total_count_sum - state.pass_initial_total))
    );
    const double considered_visit = state.sequence.empty()
        ? 0.0
        : static_cast<double>(state.sequence[std::min<std::size_t>(
            static_cast<std::size_t>(simulation_index),
            state.sequence.size() - 1
        )]);

    double max_q_scale_visits = 0.0;
    double min_pass_fresh = std::numeric_limits<double>::infinity();
    bool has_considered = false;
    for (std::int32_t index = 0; index < count; ++index) {
        // A fully solved root returned above. Otherwise at least one action
        // remains viable. Ignore refuted moves in both eligibility passes so
        // a scheduled visit count held only by a loss cannot strand the root.
        if (node.has_solved_child && action_proof(forest, edges[index]) == -1) {
            continue;
        }
        const double initial = index < static_cast<std::int32_t>(state.initial_visits.size())
            ? state.initial_visits[static_cast<std::size_t>(index)]
            : 0.0;
        const double pass_initial = index < static_cast<std::int32_t>(state.pass_initial_visits.size())
            ? state.pass_initial_visits[static_cast<std::size_t>(index)]
            : initial;
        const double cumulative_fresh = std::max(
            0.0,
            static_cast<double>(edges[index].visits + edges[index].virtual_loss) - initial
        );
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(edges[index].visits + edges[index].virtual_loss) - pass_initial
        );
        const double q_scale_visits = state.q_scale_total_visits
            ? static_cast<double>(edges[index].visits + edges[index].virtual_loss)
            : cumulative_fresh;
        max_q_scale_visits = std::max(max_q_scale_visits, q_scale_visits);
        min_pass_fresh = std::min(min_pass_fresh, pass_fresh);
        has_considered = has_considered || pass_fresh == considered_visit;
    }
    const double eligible_visit = has_considered ? considered_visit : min_pass_fresh;
    const double scale = gumbel_q_scale(forest, max_q_scale_visits);
    std::int32_t selected = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < count; ++index) {
        if (node.has_solved_child && action_proof(forest, edges[index]) == -1) {
            continue;
        }
        const double initial = index < static_cast<std::int32_t>(state.initial_visits.size())
            ? state.initial_visits[static_cast<std::size_t>(index)]
            : 0.0;
        const double pass_initial = index < static_cast<std::int32_t>(state.pass_initial_visits.size())
            ? state.pass_initial_visits[static_cast<std::size_t>(index)]
            : initial;
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(edges[index].visits + edges[index].virtual_loss) - pass_initial
        );
        if (pass_fresh != eligible_visit) {
            continue;
        }
        const float q_score = static_cast<float>(
            completed_q[static_cast<std::size_t>(index)] * scale
        );
        const double base_score = index < static_cast<std::int32_t>(state.root_base_scores.size())
            ? state.root_base_scores[static_cast<std::size_t>(index)]
            : 0.0;
        const double score = base_score + static_cast<double>(q_score);
        if (selected < 0 || score > best_score) {
            best_score = score;
            selected = index;
        }
    }
    return selected;
}

inline std::int32_t ensure_child(
    NativeForest& forest,
    const std::int32_t parent_id,
    const std::int32_t local_edge
) {
    if (!valid_node(forest, parent_id)) {
        return -1;
    }
    std::size_t edge_index = 0;
    std::uint64_t tree_id = 0;
    {
        const auto& parent = forest.nodes[static_cast<std::size_t>(parent_id)];
        if (
            !valid_edge_span(forest, parent) ||
            local_edge < 0 || local_edge >= parent.edge_count
        ) {
            return -1;
        }
        edge_index = static_cast<std::size_t>(parent.edge_begin + local_edge);
        tree_id = parent.tree_id;
        const auto child_id = forest.edges[edge_index].child;
        if (child_id >= 0) {
            if (valid_node(forest, child_id)) {
                return child_id;
            }
            // A stale child id must never become an unchecked vector index.
            // Keep only the edge index across the node-vector reservations.
            forest.edges[edge_index].child = -1;
        }
    }
    reserve_geometric(forest.nodes, 1U);
    NativeNode child;
    child.parent = parent_id;
    child.parent_edge = local_edge;
    child.tree_id = tree_id;
    forest.nodes.push_back(child);
    const auto child_id = static_cast<std::int32_t>(forest.nodes.size() - 1);
    forest.edges[edge_index].child = child_id;
    return child_id;
}

}  // namespace

MCTS_API std::int32_t mcts_api_version() noexcept {
    return kApiVersion;
}

MCTS_API std::int32_t mcts_encode_board_planes_f32(
    const std::uint64_t* piece_masks,
    const std::uint8_t* black_to_move,
    const std::uint64_t* castling_masks,
    const std::uint64_t* en_passant_masks,
    const float* halfmove_values,
    const float* fullmove_values,
    const std::int32_t batch_size,
    const std::int64_t output_stride,
    float* output
) noexcept {
    if (piece_masks == nullptr || black_to_move == nullptr
        || castling_masks == nullptr || en_passant_masks == nullptr
        || halfmove_values == nullptr || fullmove_values == nullptr
        || output == nullptr || batch_size <= 0 || output_stride < 16 * 64) {
        return 1;
    }
    encode_board_planes_batch(
        piece_masks,
        black_to_move,
        castling_masks,
        en_passant_masks,
        halfmove_values,
        fullmove_values,
        batch_size,
        output_stride,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_encode_board_planes_f16(
    const std::uint64_t* piece_masks,
    const std::uint8_t* black_to_move,
    const std::uint64_t* castling_masks,
    const std::uint64_t* en_passant_masks,
    const float* halfmove_values,
    const float* fullmove_values,
    const std::int32_t batch_size,
    const std::int64_t output_stride,
    std::uint16_t* output
) noexcept {
    if (piece_masks == nullptr || black_to_move == nullptr
        || castling_masks == nullptr || en_passant_masks == nullptr
        || halfmove_values == nullptr || fullmove_values == nullptr
        || output == nullptr || batch_size <= 0 || output_stride < 16 * 64) {
        return 1;
    }
    encode_board_planes_batch(
        piece_masks,
        black_to_move,
        castling_masks,
        en_passant_masks,
        halfmove_values,
        fullmove_values,
        batch_size,
        output_stride,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_compact_history_frame_f32(
    const std::uint8_t* compact_board,
    const std::int32_t black_pov,
    const float repetition_value,
    float* output
) noexcept {
    std::uint64_t piece_bitboards[12]{};
    if (output == nullptr || (black_pov != 0 && black_pov != 1)
        || !compact_v10_piece_bitboards(compact_board, piece_bitboards)) {
        return -1;
    }
    write_v10_history_frame_planes(
        piece_bitboards,
        black_pov != 0,
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_compact_history_frame_f16(
    const std::uint8_t* compact_board,
    const std::int32_t black_pov,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    std::uint64_t piece_bitboards[12]{};
    if (output == nullptr || (black_pov != 0 && black_pov != 1)
        || !compact_v10_piece_bitboards(compact_board, piece_bitboards)) {
        return -1;
    }
    write_v10_history_frame_planes(
        piece_bitboards,
        black_pov != 0,
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_compact_current_frame_f32(
    const std::uint8_t* compact_board,
    const std::int32_t black_to_move,
    const float repetition_value,
    float* output
) noexcept {
    std::uint64_t piece_bitboards[12]{};
    if (output == nullptr || (black_to_move != 0 && black_to_move != 1)
        || !compact_v10_piece_bitboards(compact_board, piece_bitboards)) {
        return -1;
    }
    write_v10_current_planes(
        piece_bitboards,
        black_to_move != 0,
        compact_board[32],
        compact_v10_en_passant_square(compact_board),
        compact_v10_halfmove_clock(compact_board),
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_compact_current_frame_f16(
    const std::uint8_t* compact_board,
    const std::int32_t black_to_move,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    std::uint64_t piece_bitboards[12]{};
    if (output == nullptr || (black_to_move != 0 && black_to_move != 1)
        || !compact_v10_piece_bitboards(compact_board, piece_bitboards)) {
        return -1;
    }
    write_v10_current_planes(
        piece_bitboards,
        black_to_move != 0,
        compact_board[32],
        compact_v10_en_passant_square(compact_board),
        compact_v10_halfmove_clock(compact_board),
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

template <typename Output, typename Convert>
static std::int32_t write_v10_compact_stack(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t current_index,
    const std::int32_t history_count,
    const std::int32_t history_capacity,
    const std::int32_t black_pov,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    Output* output,
    Convert convert
) noexcept {
    if (records == nullptr || output == nullptr || record_count <= 0
        || record_stride < 52 || current_index < 0 || current_index >= record_count
        || history_count < 0 || history_capacity < history_count
        || history_count > current_index || (black_pov != 0 && black_pov != 1)
        || (repetitions != nullptr && repetition_count <= current_index)
        || (repetitions == nullptr && repetition_count != 0)) {
        return -1;
    }

    constexpr std::size_t kSquares = 64U;
    constexpr std::size_t kHistoryPlanes = 13U;
    const std::int64_t first_history = current_index - history_count;
    const std::int32_t padding = history_capacity - history_count;
    for (std::int32_t index = 0; index < padding; ++index) {
        Output* frame = output + static_cast<std::size_t>(index) * kHistoryPlanes * kSquares;
        std::fill(frame, frame + kHistoryPlanes * kSquares, convert(0.0F));
        std::fill(frame + 12U * kSquares, frame + 13U * kSquares, convert(-1.0F));
    }

    const auto repetition_at = [repetitions](const std::int64_t index) noexcept {
        if (repetitions == nullptr) {
            return -1.0F;
        }
        const std::uint8_t value = repetitions[index];
        return value == 255U
            ? -1.0F
            : static_cast<float>(std::min<std::uint8_t>(2U, value)) / 2.0F;
    };

    for (std::int32_t index = 0; index < history_count; ++index) {
        const std::int64_t row = first_history + index;
        const auto* compact = records + row * record_stride;
        std::uint64_t piece_bitboards[12]{};
        if (!compact_v10_piece_bitboards(compact, piece_bitboards)) {
            return -1;
        }
        Output* frame = output
            + static_cast<std::size_t>(padding + index) * kHistoryPlanes * kSquares;
        write_v10_history_frame_planes(
            piece_bitboards,
            black_pov != 0,
            repetition_at(row),
            frame,
            convert
        );
    }

    const auto* current = records + current_index * record_stride;
    std::uint64_t current_bitboards[12]{};
    if (!compact_v10_piece_bitboards(current, current_bitboards)) {
        return -1;
    }
    Output* current_output = output
        + static_cast<std::size_t>(history_capacity) * kHistoryPlanes * kSquares;
    write_v10_current_planes(
        current_bitboards,
        black_pov != 0,
        current[32],
        compact_v10_en_passant_square(current),
        compact_v10_halfmove_clock(current),
        repetition_at(current_index),
        current_output,
        convert
    );
    return 0;
}

inline std::uint32_t read_u32_le(const std::uint8_t* value) noexcept {
    return static_cast<std::uint32_t>(value[0])
        | (static_cast<std::uint32_t>(value[1]) << 8U)
        | (static_cast<std::uint32_t>(value[2]) << 16U)
        | (static_cast<std::uint32_t>(value[3]) << 24U);
}

template <typename Output, typename Convert>
static std::int32_t write_v10_compact_stack_batch(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t* indices,
    const std::int64_t index_count,
    const std::int32_t history_capacity,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    Output* output,
    Convert convert
) noexcept {
    if (records == nullptr || indices == nullptr || output == nullptr
        || record_count <= 0 || record_stride < 52 || index_count < 0
        || history_capacity < 0
        || (repetitions != nullptr && repetition_count < record_count)
        || (repetitions == nullptr && repetition_count != 0)) {
        return -1;
    }

    constexpr std::size_t kSquares = 64U;
    const std::size_t stack_elements =
        static_cast<std::size_t>(13 * history_capacity + 32) * kSquares;
    for (std::int64_t sample = 0; sample < index_count; ++sample) {
        const std::int64_t current_index = indices[sample];
        if (current_index < 0 || current_index >= record_count) {
            return -1;
        }
        const auto* current = records + current_index * record_stride;
        const auto current_game_id = read_u32_le(current + 38);
        std::int32_t history_count = 0;
        for (std::int64_t prior = current_index - 1;
             prior >= 0 && history_count < history_capacity;
             --prior) {
            const auto* prior_record = records + prior * record_stride;
            if (read_u32_le(prior_record + 38) != current_game_id) {
                break;
            }
            ++history_count;
        }
        const auto move_index = static_cast<std::uint16_t>(current[42])
            | (static_cast<std::uint16_t>(current[43]) << 8U);
        const std::int32_t black_pov = static_cast<std::int32_t>(move_index & 1U);
        const auto status = write_v10_compact_stack<Output>(
            records,
            record_count,
            record_stride,
            current_index,
            history_count,
            history_capacity,
            black_pov,
            repetitions,
            repetition_count,
            output + static_cast<std::size_t>(sample) * stack_elements,
            convert
        );
        if (status != 0) {
            return status;
        }
    }
    return 0;
}

MCTS_API std::int32_t mcts_v10_compact_stack_batch_f32(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t* indices,
    const std::int64_t index_count,
    const std::int32_t history_capacity,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    float* output
) noexcept {
    return write_v10_compact_stack_batch<float>(
        records, record_count, record_stride, indices, index_count,
        history_capacity, repetitions, repetition_count, output,
        [](const float value) noexcept { return value; }
    );
}

MCTS_API std::int32_t mcts_v10_compact_stack_batch_f16(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t* indices,
    const std::int64_t index_count,
    const std::int32_t history_capacity,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    std::uint16_t* output
) noexcept {
    return write_v10_compact_stack_batch<std::uint16_t>(
        records, record_count, record_stride, indices, index_count,
        history_capacity, repetitions, repetition_count, output,
        [](const float value) noexcept { return float_to_half(value); }
    );
}

MCTS_API std::int32_t mcts_v10_compact_stack_f32(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t current_index,
    const std::int32_t history_count,
    const std::int32_t history_capacity,
    const std::int32_t black_pov,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    float* output
) noexcept {
    return write_v10_compact_stack(
        records, record_count, record_stride, current_index, history_count,
        history_capacity, black_pov, repetitions, repetition_count, output,
        [](const float value) noexcept { return value; }
    );
}

MCTS_API std::int32_t mcts_v10_compact_stack_f16(
    const std::uint8_t* records,
    const std::int64_t record_count,
    const std::int64_t record_stride,
    const std::int64_t current_index,
    const std::int32_t history_count,
    const std::int32_t history_capacity,
    const std::int32_t black_pov,
    const std::uint8_t* repetitions,
    const std::int64_t repetition_count,
    std::uint16_t* output
) noexcept {
    return write_v10_compact_stack(
        records, record_count, record_stride, current_index, history_count,
        history_capacity, black_pov, repetitions, repetition_count, output,
        [](const float value) noexcept { return float_to_half(value); }
    );
}

MCTS_API std::int32_t mcts_v10_history_pair_f32(
    const std::uint64_t* piece_bitboards,
    const float repetition_value,
    float* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr) {
        return -1;
    }
    write_v10_history_pair_planes(
        piece_bitboards,
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_history_pair_f16(
    const std::uint64_t* piece_bitboards,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr) {
        return -1;
    }
    write_v10_history_pair_planes(
        piece_bitboards,
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_history_frame_f32(
    const std::uint64_t* piece_bitboards,
    const std::int32_t black_pov,
    const float repetition_value,
    float* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || (black_pov != 0 && black_pov != 1)) {
        return -1;
    }
    write_v10_history_frame_planes(
        piece_bitboards,
        black_pov != 0,
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_history_frame_f16(
    const std::uint64_t* piece_bitboards,
    const std::int32_t black_pov,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || (black_pov != 0 && black_pov != 1)) {
        return -1;
    }
    write_v10_history_frame_planes(
        piece_bitboards,
        black_pov != 0,
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_current_frame_f32(
    const std::uint64_t* piece_bitboards,
    const std::int32_t black_to_move,
    const std::int32_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    float* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || (black_to_move != 0 && black_to_move != 1)
        || castling_flags < 0 || castling_flags > 15
        || en_passant_square < -1 || en_passant_square > 63
        || halfmove_clock < 0) {
        return -1;
    }
    write_v10_current_planes(
        piece_bitboards,
        black_to_move != 0,
        static_cast<std::uint8_t>(castling_flags),
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_current_frame_f16(
    const std::uint64_t* piece_bitboards,
    const std::int32_t black_to_move,
    const std::int32_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || (black_to_move != 0 && black_to_move != 1)
        || castling_flags < 0 || castling_flags > 15
        || en_passant_square < -1 || en_passant_square > 63
        || halfmove_clock < 0) {
        return -1;
    }
    write_v10_current_planes(
        piece_bitboards,
        black_to_move != 0,
        static_cast<std::uint8_t>(castling_flags),
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_current_frame_pair_f32(
    const std::uint64_t* piece_bitboards,
    const std::int32_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    float* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || castling_flags < 0 || castling_flags > 15
        || en_passant_square < -1 || en_passant_square > 63
        || halfmove_clock < 0) {
        return -1;
    }
    write_v10_current_pair_planes(
        piece_bitboards,
        static_cast<std::uint8_t>(castling_flags),
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
        [](const float value) noexcept { return value; }
    );
    return 0;
}

MCTS_API std::int32_t mcts_v10_current_frame_pair_f16(
    const std::uint64_t* piece_bitboards,
    const std::int32_t castling_flags,
    const std::int32_t en_passant_square,
    const std::int64_t halfmove_clock,
    const float repetition_value,
    std::uint16_t* output
) noexcept {
    if (piece_bitboards == nullptr || output == nullptr
        || castling_flags < 0 || castling_flags > 15
        || en_passant_square < -1 || en_passant_square > 63
        || halfmove_clock < 0) {
        return -1;
    }
    write_v10_current_pair_planes(
        piece_bitboards,
        static_cast<std::uint8_t>(castling_flags),
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
        [](const float value) noexcept { return float_to_half(value); }
    );
    return 0;
}

template <typename Output, typename Convert>
inline std::int32_t encode_v10_current_batch(
    const std::uint64_t* piece_bitboards,
    const std::uint8_t* black_to_move,
    const std::uint8_t* castling_flags,
    const std::int32_t* en_passant_squares,
    const std::int64_t* halfmove_clocks,
    const float* repetition_values,
    const std::int32_t batch_size,
    const std::int64_t output_stride,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::int64_t kFrameElements = 32 * 64;
    if (batch_size <= 0 || piece_bitboards == nullptr || black_to_move == nullptr
        || castling_flags == nullptr || en_passant_squares == nullptr
        || halfmove_clocks == nullptr || repetition_values == nullptr
        || output == nullptr || output_stride < kFrameElements) {
        return -1;
    }
    for (std::int32_t row = 0; row < batch_size; ++row) {
        if (black_to_move[row] > 1 || castling_flags[row] > 15
            || en_passant_squares[row] < -1 || en_passant_squares[row] > 63
            || halfmove_clocks[row] < 0) {
            return -2;
        }
    }
    for (std::int32_t row = 0; row < batch_size; ++row) {
        write_v10_current_planes(
            piece_bitboards + static_cast<std::size_t>(row) * 12U,
            black_to_move[row] != 0,
            castling_flags[row],
            en_passant_squares[row],
            halfmove_clocks[row],
            repetition_values[row],
            output + static_cast<std::size_t>(row) * output_stride,
            convert
        );
    }
    return 0;
}

template <typename Output, typename Convert>
inline std::int32_t encode_v10_history_pair_batch(
    const std::uint64_t* piece_bitboards,
    const float* repetition_values,
    const std::int32_t batch_size,
    const std::int64_t output_stride,
    Output* output,
    Convert convert
) noexcept {
    constexpr std::int64_t kPairElements = 2 * 13 * 64;
    if (batch_size <= 0 || piece_bitboards == nullptr || repetition_values == nullptr
        || output == nullptr || output_stride < kPairElements) {
        return -1;
    }
    for (std::int32_t row = 0; row < batch_size; ++row) {
        write_v10_history_pair_planes(
            piece_bitboards + static_cast<std::size_t>(row) * 12U,
            repetition_values[row],
            output + static_cast<std::size_t>(row) * output_stride,
            convert
        );
    }
    return 0;
}

MCTS_API std::int32_t mcts_v10_current_batch_f32(
    const std::uint64_t* piece_bitboards, const std::uint8_t* black_to_move,
    const std::uint8_t* castling_flags, const std::int32_t* en_passant_squares,
    const std::int64_t* halfmove_clocks, const float* repetition_values,
    const std::int32_t batch_size, const std::int64_t output_stride, float* output
) noexcept {
    return encode_v10_current_batch(
        piece_bitboards, black_to_move, castling_flags, en_passant_squares,
        halfmove_clocks, repetition_values, batch_size, output_stride, output,
        [](const float value) noexcept { return value; }
    );
}

MCTS_API std::int32_t mcts_v10_current_batch_f16(
    const std::uint64_t* piece_bitboards, const std::uint8_t* black_to_move,
    const std::uint8_t* castling_flags, const std::int32_t* en_passant_squares,
    const std::int64_t* halfmove_clocks, const float* repetition_values,
    const std::int32_t batch_size, const std::int64_t output_stride, std::uint16_t* output
) noexcept {
    return encode_v10_current_batch(
        piece_bitboards, black_to_move, castling_flags, en_passant_squares,
        halfmove_clocks, repetition_values, batch_size, output_stride, output,
        [](const float value) noexcept { return float_to_half(value); }
    );
}

MCTS_API std::int32_t mcts_v10_history_pair_batch_f32(
    const std::uint64_t* piece_bitboards, const float* repetition_values,
    const std::int32_t batch_size, const std::int64_t output_stride, float* output
) noexcept {
    return encode_v10_history_pair_batch(
        piece_bitboards, repetition_values, batch_size, output_stride, output,
        [](const float value) noexcept { return value; }
    );
}

MCTS_API std::int32_t mcts_v10_history_pair_batch_f16(
    const std::uint64_t* piece_bitboards, const float* repetition_values,
    const std::int32_t batch_size, const std::int64_t output_stride, std::uint16_t* output
) noexcept {
    return encode_v10_history_pair_batch(
        piece_bitboards, repetition_values, batch_size, output_stride, output,
        [](const float value) noexcept { return float_to_half(value); }
    );
}

template<typename Output, typename Convert>
std::int32_t decode_replay_planes(
    const std::uint8_t* source, const std::int32_t rows,
    const std::int32_t width, const std::int32_t channels,
    const std::int32_t* offsets, const std::int32_t* kinds,
    Output* output, Convert convert
) noexcept {
    if (!source || !offsets || !kinds || !output || rows < 0 || width <= 0 || channels <= 0) {
        return -1;
    }
    for (int c = 0; c < channels; ++c) {
        if (kinds[c] < 0 || kinds[c] > 5 || offsets[c] < 0
            || offsets[c] > width - (kinds[c] == 0 ? 8 : 64)) {
            return -2;
        }
    }
    // Decode each packed byte through a small lookup table. Metadata codes
    // are exact integer labels matching the versioned replay codec.
    std::array<std::array<Output, 8>, 256> binary{};
    std::array<std::array<Output, 256>, 5> metadata{};
    for (int value = 0; value < 256; ++value) {
        for (int bit = 0; bit < 8; ++bit) {
            binary[value][bit] = convert(static_cast<float>((value >> bit) & 1));
        }
        metadata[0][value] = convert(static_cast<float>(value) / 50.0f);
        metadata[1][value] = convert(static_cast<float>(value) / 100.0f);
        metadata[2][value] = convert(static_cast<float>(value) * 0.5f - 1.0f);
        metadata[3][value] = convert(static_cast<float>(value) / 150.0f);
        metadata[4][value] = convert(static_cast<float>(value - 16) / 16.0f);
    }
    for (int row = 0; row < rows; ++row) {
        const auto* packed = source + static_cast<std::size_t>(row) * width;
        for (int c = 0; c < channels; ++c) {
            auto* plane = output + (static_cast<std::size_t>(row) * channels + c) * 64U;
            const auto* input = packed + offsets[c];
            if (kinds[c] == 0) {
                for (int rank = 0; rank < 8; ++rank) {
                    std::memcpy(plane + rank * 8, binary[input[rank]].data(), sizeof(Output) * 8U);
                }
            } else {
                const auto& table = metadata[kinds[c] - 1];
                for (int cell = 0; cell < 64; ++cell) {
                    if (kinds[c] == 5 && input[cell] > 32) {
                        return -3;
                    }
                    plane[cell] = table[input[cell]];
                }
            }
        }
    }
    return 0;
}

MCTS_API std::int32_t mcts_decode_replay_planes_f32(
    const std::uint8_t* source, const std::int32_t rows,
    const std::int32_t width, const std::int32_t channels,
    const std::int32_t* offsets, const std::int32_t* kinds, float* output
) noexcept {
    return decode_replay_planes(source, rows, width, channels, offsets, kinds, output,
        [](float value) noexcept { return value; });
}

MCTS_API std::int32_t mcts_decode_replay_planes_f16(
    const std::uint8_t* source, const std::int32_t rows,
    const std::int32_t width, const std::int32_t channels,
    const std::int32_t* offsets, const std::int32_t* kinds, std::uint16_t* output
) noexcept {
    return decode_replay_planes(source, rows, width, channels, offsets, kinds, output,
        [](float value) noexcept { return float_to_half(value); });
}

MCTS_API std::int32_t mcts_encode_move_hash(std::int64_t move_hash, std::int32_t black) noexcept {
    const auto az = move_hash_to_az_index(move_hash, black != 0);
    const auto& table = az_to_policy_table();
    return az >= 0 && static_cast<std::size_t>(az) < table.size() ? table[az] : -1;
}

MCTS_API std::int32_t mcts_encode_move_hashes(
    const std::int64_t* move_hashes,
    const std::int32_t* node_offsets,
    const std::uint8_t* black_to_move,
    const std::int32_t node_count,
    std::int32_t* output
) noexcept {
    if (move_hashes == nullptr || node_offsets == nullptr
        || black_to_move == nullptr || output == nullptr || node_count <= 0) {
        return 1;
    }
    const auto& policy_table = az_to_policy_table();
    for (std::int32_t node_idx = 0; node_idx < node_count; ++node_idx) {
        const std::int32_t begin = node_offsets[node_idx];
        const std::int32_t end = node_offsets[node_idx + 1];
        if (begin < 0 || end < begin) {
            return 2;
        }
        for (std::int32_t move_idx = begin; move_idx < end; ++move_idx) {
            const std::int32_t az_index = move_hash_to_az_index(
                move_hashes[move_idx],
                black_to_move[node_idx] != 0
            );
            if (az_index < 0 || az_index >= static_cast<std::int32_t>(policy_table.size())) {
                return 3;
            }
            const std::int32_t policy_index = policy_table[static_cast<std::size_t>(az_index)];
            if (policy_index < 0) {
                return 4;
            }
            output[move_idx] = policy_index;
        }
    }
    return 0;
}

MCTS_API void* mcts_forest_create(
    const double c_visit,
    const double c_scale,
    const double q_scale_visit_knee,
    const double q_scale_visit_exponent,
    const double q_range_floor,
    const double q_confidence_visits,
    const std::int32_t use_mixed_value,
    const std::int32_t reserve_nodes,
    const std::int32_t reserve_edges
) noexcept {
    try {
        auto* forest = new NativeForest();
        forest->c_visit = std::max(0.0, c_visit);
        forest->c_scale = std::max(0.0, c_scale);
        forest->q_scale_visit_knee = std::max(1.0e-8, q_scale_visit_knee);
        forest->q_scale_visit_exponent = std::clamp(q_scale_visit_exponent, 0.0, 1.0);
        forest->q_confidence_visits = q_confidence_visits;
        forest->q_range_floor = std::max(1.0e-8, q_range_floor);
        forest->use_mixed_value = use_mixed_value != 0;
        if (reserve_nodes > 0) {
            forest->nodes.reserve(static_cast<std::size_t>(reserve_nodes));
        }
        if (reserve_edges > 0) {
            forest->edges.reserve(static_cast<std::size_t>(reserve_edges));
        }
        return forest;
    } catch (...) {
        return nullptr;
    }
}

MCTS_API void mcts_forest_destroy(void* context) noexcept {
    delete static_cast<NativeForest*>(context);
}

MCTS_API std::int32_t mcts_forest_add_node(
    void* context,
    const std::int32_t parent,
    const std::int32_t parent_edge,
    const std::int32_t expanded,
    const double raw_value,
    const std::int32_t root_visits,
    const double root_value_sum,
    const std::int32_t root_virtual_loss
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr) {
        return -1;
    }
    try {
        NativeNode node;
        node.parent = parent;
        node.parent_edge = parent_edge;
        node.expanded = expanded != 0;
        node.raw_value = raw_value;
        node.root_visits = root_visits;
        node.root_value_sum = root_value_sum;
        node.root_virtual_loss = root_virtual_loss;
        reserve_geometric(forest->nodes, 1U);
        forest->nodes.push_back(node);
        return static_cast<std::int32_t>(forest->nodes.size() - 1);
    } catch (...) {
        return -2;
    }
}

MCTS_API std::int32_t mcts_forest_set_edges(
    void* context,
    const std::int32_t node_id,
    const float* priors,
    const std::int32_t* visits,
    const float* value_sums,
    const std::int16_t* virtual_losses,
    const std::int32_t* child_ids,
    const std::int32_t count
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr || !valid_node(*forest, node_id) || count < 0) {
        return -1;
    }
    if (count > 0 && (
        priors == nullptr || visits == nullptr || value_sums == nullptr ||
        virtual_losses == nullptr || child_ids == nullptr
    )) {
        return -2;
    }
    try {
        reserve_geometric(forest->edges, static_cast<std::size_t>(count));
        auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
        if (node.edge_begin >= 0) {
            return -3;
        }
        node.edge_begin = static_cast<std::int32_t>(forest->edges.size());
        node.edge_count = count;
        node.expanded = true;
        node.completed_q_cache_valid = false;
        node.improved_policy_cache_valid = false;
        for (std::int32_t index = 0; index < count; ++index) {
            NativeEdge edge;
            edge.prior = priors[index];
            edge.visits = visits[index];
            edge.value_sum = value_sums[index];
            edge.virtual_loss = virtual_losses[index];
            edge.child = child_ids[index];
            forest->edges.push_back(edge);
        }
        return 0;
    } catch (...) {
        return -4;
    }
}

MCTS_API std::int32_t mcts_forest_bind_tree(
    void* context,
    const std::int32_t root_id,
    const std::uint64_t tree_id
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr || !valid_node(*forest, root_id) || tree_id == 0) {
        return -1;
    }
    if (forest->nodes[static_cast<std::size_t>(root_id)].tree_id == tree_id) {
        // Every descendant inherits its tree id when materialized, and a
        // first bind walks the complete imported subtree. Repeated searches
        // therefore need only check the already-bound root.
        return 0;
    }
    if (forest->nodes[static_cast<std::size_t>(root_id)].tree_id != 0) return -3;
    try {
        std::vector<std::int32_t> pending{root_id};
        std::vector<std::int32_t> tree_nodes;
        std::vector<std::uint8_t> visited(forest->nodes.size(), 0);
        while (!pending.empty()) {
            const auto node_id = pending.back();
            pending.pop_back();
            if (!valid_node(*forest, node_id)) return -2;
            const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            auto& seen = visited[static_cast<std::size_t>(node_id)];
            if (seen != 0) continue;
            seen = 1;
            if (node.tree_id != 0 && node.tree_id != tree_id) return -3;
            tree_nodes.push_back(node_id);
            if (!valid_edge_span(*forest, node)) return -4;
            for (std::int32_t edge_index = 0; edge_index < node.edge_count; ++edge_index) {
                const auto child_id = forest->edges[
                    static_cast<std::size_t>(node.edge_begin + edge_index)
                ].child;
                if (child_id >= 0) pending.push_back(child_id);
            }
        }
        for (const auto node_id : tree_nodes) {
            auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            node.tree_id = tree_id;
        }
        return 0;
    } catch (...) {
        return -5;
    }
}

MCTS_API std::int32_t mcts_forest_release_tree(
    void* context,
    const std::uint64_t tree_id
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr || tree_id == 0) return -1;
    for (auto& node : forest->nodes) {
        if (node.tree_id != tree_id) continue;
        node.tree_id = 0;
    }
    return 0;
}

MCTS_API std::int32_t mcts_forest_configure_root(
    void* context,
    const std::int32_t node_id,
    const std::int32_t* initial_visits,
    const std::int32_t* pass_initial_visits,
    const double* gumbel,
    const std::int32_t count,
    const std::int32_t* sequence,
    const std::int32_t sequence_count,
    const std::int32_t q_scale_total_visits
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || !valid_node(*forest, node_id) || count < 0 ||
        sequence_count < 0 || (q_scale_total_visits != 0 && q_scale_total_visits != 1) ||
        (count > 0 && (
            initial_visits == nullptr || pass_initial_visits == nullptr || gumbel == nullptr
        )) ||
        (sequence_count > 0 && sequence == nullptr)
    ) {
        return -1;
    }
    if (forest->nodes[static_cast<std::size_t>(node_id)].edge_count != count) {
        return -2;
    }
    try {
        auto& state = forest->root_states[node_id];
        state.q_scale_total_visits = q_scale_total_visits != 0;
        state.initial_visits.resize(static_cast<std::size_t>(count));
        state.pass_initial_visits.resize(static_cast<std::size_t>(count));
        state.root_base_scores.clear();
        state.sequence.clear();
        if (count > 0) {
            state.root_base_scores.assign(gumbel, gumbel + count);
        }
        if (sequence_count > 0) {
            state.sequence.assign(sequence, sequence + sequence_count);
        }
        state.pass_initial_total = 0.0;
        for (std::int32_t index = 0; index < count; ++index) {
            state.initial_visits[static_cast<std::size_t>(index)] =
                static_cast<double>(initial_visits[index]);
            state.pass_initial_visits[static_cast<std::size_t>(index)] =
                static_cast<double>(pass_initial_visits[index]);
            state.pass_initial_total += static_cast<double>(pass_initial_visits[index]);
        }
        if (count > 0) {
            const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            const auto* edges = node_edges(*forest, node);
            const double tiny = std::numeric_limits<double>::min();
            double max_prior = tiny;
            for (std::int32_t index = 0; index < count; ++index) {
                max_prior = std::max(max_prior, static_cast<double>(edges[index].prior));
            }
            const double max_log_prior = std::log(max_prior);
            for (std::int32_t index = 0; index < count; ++index) {
                const double normalized_log_prior = std::log(std::max(
                    static_cast<double>(edges[index].prior),
                    tiny
                )) - max_log_prior;
                state.root_base_scores[static_cast<std::size_t>(index)] =
                    normalized_log_prior + state.root_base_scores[static_cast<std::size_t>(index)];
            }
        }
        state.configured = true;
        return 0;
    } catch (...) {
        return -3;
    }
}

// Update only the pass-local selection state for an already configured root.
// Rebuilding root_base_scores here would repeat one log-prior reduction and
// addition per legal action at every revisiting pass; priors, Gumbel noise,
// initial visit counts and Q scaling are invariant for the whole search.
MCTS_API std::int32_t mcts_forest_configure_root_pass(
    void* context,
    const std::int32_t node_id,
    const std::int32_t* pass_initial_visits,
    const std::int32_t count,
    const std::int32_t* sequence,
    const std::int32_t sequence_count
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || !valid_node(*forest, node_id) || count < 0 ||
        sequence_count < 0 ||
        (count > 0 && pass_initial_visits == nullptr) ||
        (sequence_count > 0 && sequence == nullptr)
    ) {
        return -1;
    }
    auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
    if (node.edge_count != count) {
        return -2;
    }
    auto found = forest->root_states.find(node_id);
    if (found == forest->root_states.end()) return -3;
    auto& state = found->second;
    if (!state.configured || state.initial_visits.size() != static_cast<std::size_t>(count) ||
        state.root_base_scores.size() != static_cast<std::size_t>(count)) {
        return -3;
    }
    try {
        state.pass_initial_visits.resize(static_cast<std::size_t>(count));
        state.sequence.resize(static_cast<std::size_t>(sequence_count));
        state.pass_initial_total = 0.0;
        for (std::int32_t index = 0; index < count; ++index) {
            const double visits = static_cast<double>(pass_initial_visits[index]);
            state.pass_initial_visits[static_cast<std::size_t>(index)] = visits;
            state.pass_initial_total += visits;
        }
        for (std::int32_t index = 0; index < sequence_count; ++index) {
            state.sequence[static_cast<std::size_t>(index)] = sequence[index];
        }
        return 0;
    } catch (...) {
        return -4;
    }
}

MCTS_API std::int32_t mcts_forest_reroot(
    void* context,
    const std::int32_t node_id,
    const double raw_value,
    const std::int32_t root_visits,
    const double root_value_sum,
    const std::int32_t root_virtual_loss
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr || !valid_node(*forest, node_id)) {
        return -1;
    }
    auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
    node.parent = -1;
    node.parent_edge = -1;
    node.raw_value = raw_value;
    node.root_visits = root_visits;
    node.root_value_sum = root_value_sum;
    node.root_virtual_loss = root_virtual_loss;
    node.completed_q_cache_valid = false;
    node.improved_policy_cache_valid = false;
    forest->root_states.erase(node_id);
    return 0;
}

// Each round keeps only roots still eligible for the next round. A sparse
// endgame therefore costs O(games + selections), even with one game left.
MCTS_API std::int32_t mcts_schedule_batch(
    std::int32_t* state, std::int32_t* output, const std::int32_t games,
    const std::int32_t capacity, std::int32_t cursor
) noexcept {
    if (!state || !output || games <= 0 || capacity <= 0 ||
        cursor < 0 || cursor >= games) return -1;
    auto* remaining = state;
    const auto* limits = state + games;
    const auto* roots = limits + games;
    auto* selected = output;
    auto* active = selected + games;
    auto* indices = active + games;
    auto* root_ids = indices + capacity;
    std::fill_n(selected, games, 0);
    std::int32_t size = 0;
    for (std::int32_t i = 0; i < games; ++i) {
        if (remaining[cursor] > 0) active[size++] = cursor;
        if (++cursor == games) cursor = 0;
    }
    std::int32_t count = 0;
    while (size > 0 && count < capacity) {
        std::int32_t next_size = 0;
        for (std::int32_t i = 0; i < size && count < capacity; ++i) {
            const auto g = active[i];
            indices[count] = g;
            root_ids[count++] = roots[g];
            ++selected[g];
            if (--remaining[g] > 0 && (limits[g] <= 0 || selected[g] < limits[g]))
                active[next_size++] = g;
        }
        size = next_size;
    }
    return count;
}

MCTS_API std::int32_t mcts_forest_select_batch(
    void* context,
    const std::int32_t* root_ids,
    const std::int32_t count,
    std::int32_t* selection_ids,
    std::int32_t* leaf_ids,
    std::int32_t* leaf_parent_ids,
    std::int32_t* leaf_parent_edges,
    std::int32_t* depths,
    std::int8_t* leaf_solved_values
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || count < 0 || (count > 0 && (
            root_ids == nullptr || selection_ids == nullptr || leaf_ids == nullptr ||
            leaf_parent_ids == nullptr || leaf_parent_edges == nullptr || depths == nullptr ||
            leaf_solved_values == nullptr
        ))
    ) {
        return -1;
    }
    try {
        bool any_solved = false;
        forest->selections.reserve(forest->selections.size() + static_cast<std::size_t>(count));
        forest->selection_paths.reserve(
            forest->selection_paths.size() + static_cast<std::size_t>(count) * 8U
        );
        for (std::int32_t slot = 0; slot < count; ++slot) {
            const auto root_id = root_ids[slot];
            if (!valid_node(*forest, root_id)) {
                return -2;
            }
            const auto state = forest->root_states.find(root_id);
            const auto* root_state = state != forest->root_states.end() && state->second.configured
                ? &state->second : nullptr;
            PendingSelection selection;
            selection.path_begin = static_cast<std::int32_t>(forest->selection_paths.size());
            forest->selection_paths.push_back(root_id);
            forest->nodes[static_cast<std::size_t>(root_id)].root_virtual_loss += 1;
            auto node_id = root_id;
            while (
                valid_node(*forest, node_id) &&
                (node_id == root_id ||
                 forest->nodes[static_cast<std::size_t>(node_id)].solved_value == kUnsolved) &&
                forest->nodes[static_cast<std::size_t>(node_id)].expanded
            ) {
                std::int32_t selected = -1;
                std::int32_t edge_count = 0;
                std::size_t edge_index = 0;
                {
                    const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
                    if (node.edge_count <= 0 || !valid_edge_span(*forest, node)) {
                        break;
                    }
                    edge_count = node.edge_count;
                    selected = (node_id == root_id && root_state)
                      ? select_root(*forest, node_id, *root_state)
                      : select_interior(*forest, node_id);
                    if (selected >= 0 && selected < edge_count) {
                        edge_index = static_cast<std::size_t>(node.edge_begin + selected);
                    }
                }
                if (selected < 0 || selected >= edge_count) {
                    break;
                }
                forest->edges[edge_index].virtual_loss = static_cast<std::int16_t>(
                    forest->edges[edge_index].virtual_loss + 1
                );
                const auto child_id = ensure_child(*forest, node_id, selected);
                if (!valid_node(*forest, child_id)) {
                    forest->edges[edge_index].virtual_loss = static_cast<std::int16_t>(
                        forest->edges[edge_index].virtual_loss - 1
                    );
                    return -4;
                }
                forest->selection_paths.push_back(child_id);
                node_id = child_id;
            }
            if (!valid_node(*forest, node_id)) {
                return -5;
            }
            selection.path_count = static_cast<std::int32_t>(
                forest->selection_paths.size()
            ) - selection.path_begin;
            const auto selection_id = static_cast<std::int32_t>(forest->selections.size());
            forest->selections.push_back(selection);
            const auto& leaf = forest->nodes[static_cast<std::size_t>(node_id)];
            selection_ids[slot] = selection_id;
            leaf_ids[slot] = node_id;
            leaf_parent_ids[slot] = leaf.parent;
            leaf_parent_edges[slot] = leaf.parent_edge;
            depths[slot] = forest->selections.back().path_count;
            leaf_solved_values[slot] = leaf.solved_value;
            any_solved |= leaf.solved_value != kUnsolved;
        }
        return any_solved ? 1 : 0;
    } catch (...) {
        return -3;
    }
}

MCTS_API std::int32_t mcts_forest_expand(
    void* context,
    const std::int32_t node_id,
    const float* priors,
    const std::int32_t count,
    const double raw_value
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || !valid_node(*forest, node_id) || count < 0 ||
        (count > 0 && priors == nullptr)
    ) {
        return -1;
    }
    try {
        reserve_geometric(forest->edges, static_cast<std::size_t>(count));
        auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
        if (node.expanded) {
            return 1;
        }
        node.raw_value = raw_value;
        node.expanded = true;
        node.completed_q_cache_valid = false;
        node.improved_policy_cache_valid = false;
        node.edge_begin = static_cast<std::int32_t>(forest->edges.size());
        node.edge_count = count;
        for (std::int32_t index = 0; index < count; ++index) {
            NativeEdge edge;
            edge.prior = priors[index];
            forest->edges.push_back(edge);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

MCTS_API std::int32_t mcts_forest_expand_batch(
    void* context,
    const std::int32_t* node_ids,
    const std::int32_t* prior_offsets,
    const float* priors,
    const double* raw_values,
    const std::int32_t count
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || count < 0 ||
        (count > 0 && (
            node_ids == nullptr || prior_offsets == nullptr || raw_values == nullptr
        ))
    ) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }
    const auto total_priors = prior_offsets[count];
    if (prior_offsets[0] != 0 || total_priors < 0 || (total_priors > 0 && priors == nullptr)) {
        return -2;
    }
    for (std::int32_t slot = 0; slot < count; ++slot) {
        if (
            !valid_node(*forest, node_ids[slot]) ||
            prior_offsets[slot] < 0 ||
            prior_offsets[slot + 1] < prior_offsets[slot]
        ) {
            return -3;
        }
    }
    try {
        // One geometric reservation per inference batch avoids both repeated
        // allocator traffic and repeated copying of the growing edge pool.
        reserve_geometric(forest->edges, static_cast<std::size_t>(total_priors));
        std::int32_t expanded = 0;
        for (std::int32_t slot = 0; slot < count; ++slot) {
            auto& node = forest->nodes[static_cast<std::size_t>(node_ids[slot])];
            if (node.expanded) {
                continue;
            }
            const auto begin = prior_offsets[slot];
            const auto end = prior_offsets[slot + 1];
            node.raw_value = raw_values[slot];
            node.expanded = true;
            node.completed_q_cache_valid = false;
            node.improved_policy_cache_valid = false;
            node.edge_begin = static_cast<std::int32_t>(forest->edges.size());
            node.edge_count = end - begin;
            for (auto index = begin; index < end; ++index) {
                NativeEdge edge;
                edge.prior = priors[index];
                forest->edges.push_back(edge);
            }
            ++expanded;
        }
        return expanded;
    } catch (...) {
        return -4;
    }
}

MCTS_API std::int32_t mcts_forest_backup_batch(
    void* context,
    const std::int32_t* selection_ids,
    const double* values,
    const std::int32_t count
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || count < 0 ||
        (count > 0 && (selection_ids == nullptr || values == nullptr))
    ) {
        return -1;
    }
    // Validate every path before mutating any visit/value counters. Besides
    // turning native corruption into a recoverable Python exception, this
    // avoids leaving a half-backed-up batch when one path is invalid.
    for (std::int32_t slot = 0; slot < count; ++slot) {
        const auto selection_id = selection_ids[slot];
        if (
            selection_id < 0 ||
            static_cast<std::size_t>(selection_id) >= forest->selections.size()
        ) {
            return -2;
        }
        auto& selection = forest->selections[static_cast<std::size_t>(selection_id)];
        if (
            !selection.active || selection.path_begin < 0 || selection.path_count <= 0 ||
            static_cast<std::size_t>(selection.path_begin + selection.path_count) >
                forest->selection_paths.size()
        ) {
            return -3;
        }
        for (std::int32_t offset = 0; offset < selection.path_count; ++offset) {
            const auto node_id = forest->selection_paths[
                static_cast<std::size_t>(selection.path_begin + offset)
            ];
            if (!valid_node(*forest, node_id)) {
                return -4;
            }
            const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            if (!valid_parent_link(*forest, node)) {
                return -5;
            }
        }
    }
    for (std::int32_t slot = 0; slot < count; ++slot) {
        const auto selection_id = selection_ids[slot];
        auto& selection = forest->selections[static_cast<std::size_t>(selection_id)];
        double value = values[slot];
        for (std::int32_t offset = selection.path_count - 1; offset >= 0; --offset) {
            const auto node_id = forest->selection_paths[
                static_cast<std::size_t>(selection.path_begin + offset)
            ];
            auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            if (node.solved_value != kUnsolved) {
                value = static_cast<double>(node.solved_value);
            }
            node.completed_q_cache_valid = false;
            node.improved_policy_cache_valid = false;
            if (node.parent >= 0) {
                auto& parent = forest->nodes[static_cast<std::size_t>(node.parent)];
                parent.completed_q_cache_valid = false;
                parent.improved_policy_cache_valid = false;
                auto& edge = forest->edges[
                    static_cast<std::size_t>(parent.edge_begin + node.parent_edge)
                ];
                edge.visits += 1;
                // A proof supersedes every earlier estimate of this node,
                // including visits inherited from a previous root. Sums are
                // in child POV. Only the value changes, never the visit count.
                edge.value_sum = node.solved_value != kUnsolved
                    ? static_cast<float>(value * edge.visits)
                    : static_cast<float>(static_cast<double>(edge.value_sum) + value);
                edge.virtual_loss = static_cast<std::int16_t>(edge.virtual_loss - 1);
            } else {
                node.root_visits += 1;
                node.root_value_sum = node.solved_value != kUnsolved
                    ? value * node.root_visits
                    : node.root_value_sum + value;
                node.root_virtual_loss -= 1;
            }
            value = -value;
        }
        selection.active = false;
    }
    // Every selection batch is backed up before the next selection call.
    // Releasing these paths here keeps a persistent forest bounded.
    forest->selections.clear();
    forest->selection_paths.clear();
    return 0;
}

MCTS_API std::int32_t mcts_forest_mark_terminal_batch(
    void* context,
    const std::int32_t* selection_ids,
    const std::int8_t* exact_values,
    const std::int32_t count
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || count < 0 ||
        (count > 0 && (selection_ids == nullptr || exact_values == nullptr))
    ) {
        return -1;
    }
    // Validate the complete batch first so invalid IDs or contradictory exact
    // results never leave a partially updated proof graph.
    for (std::int32_t slot = 0; slot < count; ++slot) {
        const auto value = exact_values[slot];
        const auto selection_id = selection_ids[slot];
        if (value < -1 || value > 1 || selection_id < 0 ||
            static_cast<std::size_t>(selection_id) >= forest->selections.size()) {
            return -2;
        }
        const auto& selection = forest->selections[static_cast<std::size_t>(selection_id)];
        if (!selection.active || selection.path_begin < 0 || selection.path_count <= 0 ||
            static_cast<std::size_t>(selection.path_begin + selection.path_count) >
                forest->selection_paths.size()) {
            return -3;
        }
        for (std::int32_t offset = 0; offset < selection.path_count; ++offset) {
            const auto path_node = forest->selection_paths[
                static_cast<std::size_t>(selection.path_begin + offset)
            ];
            if (!valid_node(*forest, path_node) ||
                !valid_parent_link(*forest, forest->nodes[static_cast<std::size_t>(path_node)])) {
                return -4;
            }
        }
        const auto leaf_id = forest->selection_paths[
            static_cast<std::size_t>(selection.path_begin + selection.path_count - 1)
        ];
        const auto current = forest->nodes[static_cast<std::size_t>(leaf_id)].solved_value;
        if (current != kUnsolved && current != value) {
            return -5;
        }
        for (std::int32_t previous = 0; previous < slot; ++previous) {
            const auto& previous_selection = forest->selections[
                static_cast<std::size_t>(selection_ids[previous])
            ];
            const auto previous_leaf = forest->selection_paths[
                static_cast<std::size_t>(previous_selection.path_begin +
                                         previous_selection.path_count - 1)
            ];
            if (previous_leaf == leaf_id && exact_values[previous] != value) {
                return -5;
            }
        }
    }

    for (std::int32_t slot = 0; slot < count; ++slot) {
        const auto& selection = forest->selections[static_cast<std::size_t>(selection_ids[slot])];
        const auto leaf_offset = static_cast<std::size_t>(
            selection.path_begin + selection.path_count - 1
        );
        const auto leaf_id = forest->selection_paths[leaf_offset];
        auto& leaf = forest->nodes[static_cast<std::size_t>(leaf_id)];
        leaf.solved_value = exact_values[slot];
        leaf.raw_value = static_cast<double>(exact_values[slot]);
        leaf.completed_q_cache_valid = false;
        leaf.improved_policy_cache_valid = false;

        for (std::int32_t offset = selection.path_count - 2; offset >= 0; --offset) {
            const auto node_id = forest->selection_paths[
                static_cast<std::size_t>(selection.path_begin + offset)
            ];
            auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
            node.has_solved_child = true;
            node.completed_q_cache_valid = false;
            node.improved_policy_cache_valid = false;
            // Only a new proof can change the next ancestor's legal outcomes.
            // The normal backup still updates every edge on the path.
            if (node.solved_value != kUnsolved) break;
            node.solved_value = derive_node_proof(*forest, node);
            if (node.solved_value == kUnsolved) break;
        }
    }
    return 0;
}

MCTS_API std::int32_t mcts_forest_export_action_proofs(
    void* context,
    const std::int32_t node_id,
    std::int8_t* action_values,
    const std::int32_t edge_capacity
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (forest == nullptr || !valid_node(*forest, node_id)) {
        return -1;
    }
    const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
    if (!valid_edge_span(*forest, node) || edge_capacity < node.edge_count ||
        (node.edge_count > 0 && action_values == nullptr)) {
        return -2;
    }
    if (!node.has_solved_child) return 0;
    const auto* edges = node_edges(*forest, node);
    for (std::int32_t index = 0; index < node.edge_count; ++index) {
        action_values[index] = action_proof(*forest, edges[index]);
    }
    return node.edge_count;
}

MCTS_API std::int32_t mcts_forest_export_node(
    void* context,
    const std::int32_t node_id,
    std::int32_t* root_visits,
    double* root_value_sum,
    std::int32_t* root_virtual_loss,
    std::int32_t* visits,
    float* value_sums,
    std::int16_t* virtual_losses,
    float* total_counts,
    const std::int32_t edge_capacity
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || !valid_node(*forest, node_id) ||
        root_visits == nullptr || root_value_sum == nullptr ||
        root_virtual_loss == nullptr
    ) {
        return -1;
    }
    const auto& node = forest->nodes[static_cast<std::size_t>(node_id)];
    if (edge_capacity < node.edge_count || (node.edge_count > 0 && (
        visits == nullptr || value_sums == nullptr || virtual_losses == nullptr ||
        total_counts == nullptr
    ))) {
        return -2;
    }
    *root_visits = node.root_visits;
    *root_value_sum = node.root_value_sum;
    *root_virtual_loss = node.root_virtual_loss;
    const auto* edges = node_edges(*forest, node);
    for (std::int32_t index = 0; index < node.edge_count; ++index) {
        visits[index] = edges[index].visits;
        value_sums[index] = edges[index].value_sum;
        virtual_losses[index] = edges[index].virtual_loss;
        total_counts[index] = static_cast<float>(
            edges[index].visits + edges[index].virtual_loss
        );
    }
    return node.edge_count;
}

MCTS_API std::int32_t mcts_forest_node_count(void* context) noexcept {
    const auto* forest = static_cast<const NativeForest*>(context);
    return forest == nullptr ? -1 : static_cast<std::int32_t>(forest->nodes.size());
}

MCTS_API std::int32_t mcts_forest_edge_count(void* context) noexcept {
    const auto* forest = static_cast<const NativeForest*>(context);
    return forest == nullptr ? -1 : static_cast<std::int32_t>(forest->edges.size());
}

MCTS_API std::int32_t mcts_forest_export_all(
    void* context,
    std::int32_t* node_edge_begins,
    std::int32_t* node_edge_counts,
    std::int32_t* root_visits,
    double* root_value_sums,
    std::int32_t* root_virtual_losses,
    std::int32_t* edge_visits,
    float* edge_value_sums,
    std::int16_t* edge_virtual_losses,
    float* edge_total_counts,
    const std::int32_t node_capacity,
    const std::int32_t edge_capacity
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr ||
        node_capacity < static_cast<std::int32_t>(forest->nodes.size()) ||
        edge_capacity < static_cast<std::int32_t>(forest->edges.size()) ||
        node_edge_begins == nullptr || node_edge_counts == nullptr ||
        root_visits == nullptr || root_value_sums == nullptr ||
        root_virtual_losses == nullptr ||
        (!forest->edges.empty() && (
            edge_visits == nullptr || edge_value_sums == nullptr ||
            edge_virtual_losses == nullptr || edge_total_counts == nullptr
        ))
    ) {
        return -1;
    }
    for (std::size_t index = 0; index < forest->nodes.size(); ++index) {
        const auto& node = forest->nodes[index];
        node_edge_begins[index] = node.edge_begin;
        node_edge_counts[index] = node.edge_count;
        root_visits[index] = node.root_visits;
        root_value_sums[index] = node.root_value_sum;
        root_virtual_losses[index] = node.root_virtual_loss;
    }
    for (std::size_t index = 0; index < forest->edges.size(); ++index) {
        const auto& edge = forest->edges[index];
        edge_visits[index] = edge.visits;
        edge_value_sums[index] = edge.value_sum;
        edge_virtual_losses[index] = edge.virtual_loss;
        edge_total_counts[index] = static_cast<float>(
            edge.visits + edge.virtual_loss
        );
    }
    return 0;
}

MCTS_API std::int32_t mcts_forest_compact(
    void* context,
    const std::int32_t* root_ids,
    const std::int32_t root_count,
    std::int32_t* old_to_new,
    const std::int32_t old_capacity
) noexcept {
    auto* forest = static_cast<NativeForest*>(context);
    if (
        forest == nullptr || root_count < 0 ||
        (root_count > 0 && root_ids == nullptr) ||
        old_to_new == nullptr ||
        old_capacity < static_cast<std::int32_t>(forest->nodes.size())
    ) {
        return -1;
    }
    if (!forest->selections.empty() || !forest->selection_paths.empty()) {
        return -2;
    }

    try {
        const auto old_node_count = static_cast<std::int32_t>(forest->nodes.size());
        std::fill(old_to_new, old_to_new + old_node_count, -1);
        std::vector<std::uint8_t> is_root(
            static_cast<std::size_t>(old_node_count),
            static_cast<std::uint8_t>(0)
        );
        std::vector<std::int32_t> pending;
        std::vector<NativeNode> compact_nodes;
        std::vector<NativeEdge> compact_edges;
        std::vector<std::int32_t> compact_parents;
        std::vector<std::int32_t> compact_parent_edges;

        auto enqueue = [&](const std::int32_t old_id) -> std::int32_t {
            if (!valid_node(*forest, old_id)) {
                return -1;
            }
            auto& mapped = old_to_new[old_id];
            if (mapped >= 0) {
                return mapped;
            }
            mapped = static_cast<std::int32_t>(compact_nodes.size());
            compact_nodes.emplace_back();
            compact_parents.push_back(-1);
            compact_parent_edges.push_back(-1);
            pending.push_back(old_id);
            return mapped;
        };

        for (std::int32_t index = 0; index < root_count; ++index) {
            const auto root_id = root_ids[index];
            if (!valid_node(*forest, root_id)) {
                return -3;
            }
            is_root[static_cast<std::size_t>(root_id)] = 1;
            if (enqueue(root_id) < 0) {
                return -4;
            }
        }

        std::size_t cursor = 0;
        while (cursor < pending.size()) {
            const auto old_id = pending[cursor++];
            if (!valid_node(*forest, old_id)) {
                return -5;
            }
            const auto new_id = old_to_new[old_id];
            const auto& old_node = forest->nodes[static_cast<std::size_t>(old_id)];
            if (!valid_edge_span(*forest, old_node)) {
                return -6;
            }
            NativeNode new_node = old_node;
            new_node.edge_begin = (
                old_node.edge_count > 0
                ? static_cast<std::int32_t>(compact_edges.size())
                : -1
            );
            new_node.parent = compact_parents[static_cast<std::size_t>(new_id)];
            new_node.parent_edge = compact_parent_edges[static_cast<std::size_t>(new_id)];
            if (is_root[static_cast<std::size_t>(old_id)] != 0) {
                new_node.parent = -1;
                new_node.parent_edge = -1;
            }
            compact_nodes[static_cast<std::size_t>(new_id)] = std::move(new_node);

            for (std::int32_t edge_index = 0; edge_index < old_node.edge_count; ++edge_index) {
                NativeEdge edge = forest->edges[
                    static_cast<std::size_t>(old_node.edge_begin + edge_index)
                ];
                if (edge.child >= 0 && valid_node(*forest, edge.child)) {
                    const auto old_child = edge.child;
                    const auto new_child = enqueue(old_child);
                    if (new_child < 0) {
                        return -7;
                    }
                    edge.child = new_child;
                    if (
                        is_root[static_cast<std::size_t>(old_child)] == 0 &&
                        compact_parents[static_cast<std::size_t>(new_child)] < 0
                    ) {
                        compact_parents[static_cast<std::size_t>(new_child)] = new_id;
                        compact_parent_edges[static_cast<std::size_t>(new_child)] = edge_index;
                    }
                } else {
                    edge.child = -1;
                }
                compact_edges.push_back(edge);
            }
        }

        // Parents may have been assigned after a child placeholder was queued.
        for (std::size_t new_id = 0; new_id < compact_nodes.size(); ++new_id) {
            auto& node = compact_nodes[new_id];
            const auto old_id = pending[new_id];
            if (is_root[static_cast<std::size_t>(old_id)] != 0) {
                node.parent = -1;
                node.parent_edge = -1;
            } else {
                node.parent = compact_parents[new_id];
                node.parent_edge = compact_parent_edges[new_id];
            }
        }

        forest->nodes.swap(compact_nodes);
        forest->edges.swap(compact_edges);
        forest->root_states.clear();
        forest->selections.clear();
        forest->selection_paths.clear();
        return static_cast<std::int32_t>(forest->nodes.size());
    } catch (...) {
        return -4;
    }
}

MCTS_API std::int32_t mcts_hash_positions(
    const std::uint8_t* boards,
    const std::int64_t board_stride_bytes,
    const std::int64_t board_bytes_per_position,
    const std::int16_t* legal_indices,
    const std::int64_t legal_stride,
    const std::int16_t* legal_counts,
    const std::int32_t size,
    std::uint64_t* output
) noexcept {
    if (!valid_size(size) || boards == nullptr || legal_indices == nullptr ||
        legal_counts == nullptr || output == nullptr || board_stride_bytes <= 0 ||
        board_bytes_per_position <= 0 || legal_stride <= 0) {
        return -1;
    }

    for (std::int32_t index = 0; index < size; ++index) {
        std::uint64_t first = UINT64_C(0x243f6a8885a308d3) ^
                              static_cast<std::uint64_t>(board_bytes_per_position);
        std::uint64_t second = UINT64_C(0x13198a2e03707344);
        hash_bytes(
            boards + static_cast<std::int64_t>(index) * board_stride_bytes,
            static_cast<std::size_t>(board_bytes_per_position),
            first,
            second
        );

        const auto legal_count = static_cast<std::int32_t>(legal_counts[index]);
        if (legal_count < 0 || legal_count > legal_stride) return -2;
        const auto* legal_row = legal_indices + static_cast<std::int64_t>(index) * legal_stride;
        hash_bytes(
            reinterpret_cast<const std::uint8_t*>(&legal_count),
            sizeof(legal_count),
            first,
            second
        );
        hash_bytes(
            reinterpret_cast<const std::uint8_t*>(legal_row),
            static_cast<std::size_t>(legal_count) * sizeof(std::int16_t),
            first,
            second
        );
        output[2 * index] = avalanche(first ^ static_cast<std::uint64_t>(legal_count));
        output[2 * index + 1] = avalanche(second ^ first ^ UINT64_C(0xa4093822299f31d0));
    }
    return 0;
}

MCTS_API std::int32_t mcts_completed_q(
    const std::int32_t* visit_counts,
    const float* value_sums,
    const float* priors,
    const std::int32_t size,
    double raw_value,
    const std::int32_t use_mixed_value,
    const double q_range_floor,
    const double q_confidence_visits,
    double* output,
    const double* evidence,
    const std::int32_t normalize
) noexcept {
    if (!valid_size(size) || visit_counts == nullptr || value_sums == nullptr ||
        priors == nullptr || output == nullptr) {
        return -1;
    }
    normalize_completed_q(
        size, raw_value, use_mixed_value != 0, q_range_floor, q_confidence_visits, output,
        [visit_counts](int i) { return visit_counts[i]; },
        [value_sums](int i) { return value_sums[i]; },
        [priors](int i) { return priors[i]; }, evidence, normalize != 0
    );
    return 0;
}

MCTS_API std::int32_t mcts_improved_policy(
    const double* log_priors,
    const float* priors,
    const double* completed_q,
    const std::int32_t size,
    const double max_visit,
    const double c_visit,
    const double c_scale,
    const double q_scale_visit_knee,
    const double q_scale_visit_exponent,
    float* output
) noexcept {
    if (!valid_size(size) || log_priors == nullptr || priors == nullptr ||
        completed_q == nullptr || output == nullptr) {
        return -1;
    }

    const double scale = gumbel_q_scale(
        c_visit, c_scale, max_visit, q_scale_visit_knee, q_scale_visit_exponent
    );
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < size; ++index) {
        // q_score_scratch is float32 in the Python implementation. Preserve
        // that rounding before adding it to the float64 policy logits.
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double logit = log_priors[index] + static_cast<double>(q_score);
        maximum = std::max(maximum, logit);
    }

    double total = 0.0;
    for (std::int32_t index = 0; index < size; ++index) {
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double probability = std::exp(
            log_priors[index] + static_cast<double>(q_score) - maximum
        );
        total += probability;
    }

    if (!(total > 0.0) || !std::isfinite(total)) {
        double prior_total = 0.0;
        for (std::int32_t index = 0; index < size; ++index) {
            prior_total += static_cast<double>(priors[index]);
        }
        if (prior_total > 0.0) {
            for (std::int32_t index = 0; index < size; ++index) {
                output[index] = static_cast<float>(static_cast<double>(priors[index]) / prior_total);
            }
        } else {
            const float uniform = 1.0F / static_cast<float>(size);
            std::fill(output, output + size, uniform);
        }
        return 0;
    }

    for (std::int32_t index = 0; index < size; ++index) {
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double probability = std::exp(
            log_priors[index] + static_cast<double>(q_score) - maximum
        );
        output[index] = static_cast<float>(probability / total);
    }
    return 0;
}

MCTS_API std::int32_t mcts_select_root(
    const double* log_priors,
    const double* gumbel,
    const double* completed_q,
    const double* initial_visits,
    const double* pass_initial_visits,
    std::int32_t* visit_counts,
    float* total_counts,
    std::int16_t* virtual_losses,
    const std::int32_t size,
    const double considered_visit,
    const double c_visit,
    const double c_scale,
    const double q_scale_visit_knee,
    const double q_scale_visit_exponent,
    const std::int32_t apply_virtual_loss,
    const std::int32_t q_scale_total_visits
) noexcept {
    if (!valid_size(size) || log_priors == nullptr || gumbel == nullptr ||
        completed_q == nullptr || initial_visits == nullptr ||
        pass_initial_visits == nullptr || visit_counts == nullptr ||
        total_counts == nullptr || virtual_losses == nullptr ||
        (q_scale_total_visits != 0 && q_scale_total_visits != 1)) {
        return -1;
    }

    double maximum_log_prior = -std::numeric_limits<double>::infinity();
    double max_q_scale_visits = 0.0;
    double min_pass_fresh = std::numeric_limits<double>::infinity();
    bool has_eligible = false;
    for (std::int32_t index = 0; index < size; ++index) {
        maximum_log_prior = std::max(maximum_log_prior, log_priors[index]);
        const double cumulative_fresh = std::max(
            0.0,
            static_cast<double>(total_counts[index]) - initial_visits[index]
        );
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(total_counts[index]) - pass_initial_visits[index]
        );
        max_q_scale_visits = std::max(
            max_q_scale_visits,
            q_scale_total_visits != 0
                ? static_cast<double>(total_counts[index])
                : cumulative_fresh
        );
        min_pass_fresh = std::min(min_pass_fresh, pass_fresh);
        has_eligible = has_eligible || (pass_fresh == considered_visit);
    }

    const double eligible_visit = has_eligible ? considered_visit : min_pass_fresh;
    const double scale = gumbel_q_scale(
        c_visit, c_scale, max_q_scale_visits,
        q_scale_visit_knee, q_scale_visit_exponent
    );
    std::int32_t selected = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < size; ++index) {
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(total_counts[index]) - pass_initial_visits[index]
        );
        if (pass_fresh != eligible_visit) {
            continue;
        }
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double score = (log_priors[index] - maximum_log_prior) + gumbel[index] +
                             static_cast<double>(q_score);
        if (score > best_score) {
            best_score = score;
            selected = index;
        }
    }
    if (apply_virtual_loss != 0) {
        apply_virtual_visit(selected, visit_counts, total_counts, virtual_losses);
    }
    return selected;
}

MCTS_API std::int32_t mcts_final_action(
    const double* log_priors,
    const double* gumbel,
    const double* completed_q,
    const double* initial_visits,
    const std::int32_t* visit_counts,
    const std::int32_t size,
    const double c_visit,
    const double c_scale,
    const double q_scale_visit_knee,
    const double q_scale_visit_exponent,
    const std::int32_t q_scale_total_visits
) noexcept {
    if (!valid_size(size) || log_priors == nullptr || gumbel == nullptr ||
        completed_q == nullptr || initial_visits == nullptr || visit_counts == nullptr ||
        (q_scale_total_visits != 0 && q_scale_total_visits != 1)) {
        return -1;
    }

    double maximum_log_prior = -std::numeric_limits<double>::infinity();
    double most_visited = 0.0;
    double max_q_scale_visits = 0.0;
    for (std::int32_t index = 0; index < size; ++index) {
        maximum_log_prior = std::max(maximum_log_prior, log_priors[index]);
        most_visited = std::max(
            most_visited,
            std::max(0.0, static_cast<double>(visit_counts[index]) - initial_visits[index])
        );
        max_q_scale_visits = std::max(
            max_q_scale_visits,
            q_scale_total_visits != 0
                ? static_cast<double>(visit_counts[index])
                : std::max(0.0, static_cast<double>(visit_counts[index]) - initial_visits[index])
        );
    }

    const double scale = gumbel_q_scale(
        c_visit, c_scale, max_q_scale_visits,
        q_scale_visit_knee, q_scale_visit_exponent
    );
    std::int32_t selected = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < size; ++index) {
        const double fresh = std::max(
            0.0,
            static_cast<double>(visit_counts[index]) - initial_visits[index]
        );
        if (fresh != most_visited) {
            continue;
        }
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double score = (log_priors[index] - maximum_log_prior) + gumbel[index] +
                             static_cast<double>(q_score);
        if (score > best_score) {
            best_score = score;
            selected = index;
        }
    }
    return selected;
}

MCTS_API std::int32_t mcts_final_action_eligible(
    const double* log_priors,
    const double* gumbel,
    const double* completed_q,
    const double* initial_visits,
    const double* pass_initial_visits,
    const std::int32_t* visit_counts,
    const std::int32_t size,
    const double final_visit_threshold,
    const double c_visit,
    const double c_scale,
    const double q_scale_visit_knee,
    const double q_scale_visit_exponent,
    const std::int32_t q_scale_total_visits
) noexcept {
    if (!valid_size(size) || log_priors == nullptr || gumbel == nullptr ||
        completed_q == nullptr || initial_visits == nullptr ||
        pass_initial_visits == nullptr || visit_counts == nullptr ||
        (q_scale_total_visits != 0 && q_scale_total_visits != 1)) {
        return -1;
    }

    double maximum_log_prior = -std::numeric_limits<double>::infinity();
    double max_q_scale_visits = 0.0;
    double min_pass_fresh = std::numeric_limits<double>::infinity();
    bool has_finalist = false;
    for (std::int32_t index = 0; index < size; ++index) {
        maximum_log_prior = std::max(maximum_log_prior, log_priors[index]);
        const double cumulative_fresh = std::max(
            0.0,
            static_cast<double>(visit_counts[index]) - initial_visits[index]
        );
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(visit_counts[index]) - pass_initial_visits[index]
        );
        max_q_scale_visits = std::max(
            max_q_scale_visits,
            q_scale_total_visits != 0
                ? static_cast<double>(visit_counts[index])
                : cumulative_fresh
        );
        min_pass_fresh = std::min(min_pass_fresh, pass_fresh);
        has_finalist = has_finalist || pass_fresh == final_visit_threshold;
    }

    const double eligible_visit = has_finalist ? final_visit_threshold : min_pass_fresh;
    const double scale = gumbel_q_scale(
        c_visit, c_scale, max_q_scale_visits,
        q_scale_visit_knee, q_scale_visit_exponent
    );
    std::int32_t selected = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < size; ++index) {
        const double pass_fresh = std::max(
            0.0,
            static_cast<double>(visit_counts[index]) - pass_initial_visits[index]
        );
        if (pass_fresh != eligible_visit) {
            continue;
        }
        const float q_score = static_cast<float>(completed_q[index] * scale);
        const double score = (log_priors[index] - maximum_log_prior) + gumbel[index] +
                             static_cast<double>(q_score);
        if (score > best_score) {
            best_score = score;
            selected = index;
        }
    }
    return selected;
}

MCTS_API std::int32_t mcts_soften_policy(
    const float* probabilities,
    const std::int32_t size,
    const double temperature,
    float* output
) noexcept {
    if (!valid_size(size) || probabilities == nullptr || output == nullptr) {
        return -1;
    }
    const double tiny = std::numeric_limits<double>::min();
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::int32_t index = 0; index < size; ++index) {
        const double logit = std::log(std::max(static_cast<double>(probabilities[index]), tiny)) /
                             temperature;
        maximum = std::max(maximum, logit);
    }
    double total = 0.0;
    for (std::int32_t index = 0; index < size; ++index) {
        const double logit = std::log(std::max(static_cast<double>(probabilities[index]), tiny)) /
                             temperature;
        total += std::exp(logit - maximum);
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        std::copy(probabilities, probabilities + size, output);
        return 0;
    }
    for (std::int32_t index = 0; index < size; ++index) {
        const double logit = std::log(std::max(static_cast<double>(probabilities[index]), tiny)) /
                             temperature;
        output[index] = static_cast<float>(std::exp(logit - maximum) / total);
    }
    return 0;
}
