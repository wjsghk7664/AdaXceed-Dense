// GBNF grammar core adapted for VoltaXceed (see vx_gbnf.h for the list of changes).
// Origin: llama.cpp src/llama-grammar.cpp (anyei/llamacpp-v100 commit d6c02899), MIT License,
// Copyright (c) 2023-2026 The ggml authors (third_party/llama/LICENSE).
#include "vx_gbnf.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>

#define MAX_REPETITION_THRESHOLD 2000

namespace vx::gbnf {

//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
std::pair<uint32_t, const char*> decode_utf8(const char* src) {
  static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
  uint8_t first_byte = static_cast<uint8_t>(*src);
  uint8_t highbits = first_byte >> 4;
  int len = lookup[highbits];
  uint8_t mask = static_cast<uint8_t>((1 << (8 - len)) - 1);
  uint32_t value = first_byte & mask;
  const char* end = src + len;  // may overrun!
  const char* pos = src + 1;
  for (; pos < end && *pos; pos++) {
    value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
  }
  return std::make_pair(value, pos);
}

std::pair<std::vector<uint32_t>, partial_utf8> decode_utf8(const std::string& src, partial_utf8 partial_start) {
  static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
  const char* pos = src.c_str();
  std::vector<uint32_t> code_points;

  // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
  code_points.reserve(src.size() + 1);
  uint32_t value = partial_start.value;
  int n_remain = partial_start.n_remain;

  // continue previous decode, if applicable
  while (*pos != 0 && n_remain > 0) {
    uint8_t next_byte = static_cast<uint8_t>(*pos);
    if ((next_byte >> 6) != 2) {
      // invalid sequence, abort
      code_points.push_back(0);
      return std::make_pair(std::move(code_points), partial_utf8{0, -1});
    }
    value = (value << 6) + (next_byte & 0x3F);
    ++pos;
    --n_remain;
  }

  if (partial_start.n_remain > 0 && n_remain == 0) {
    code_points.push_back(value);
  }

  // decode any subsequent utf-8 sequences, which may end in an incomplete one
  while (*pos != 0) {
    uint8_t first_byte = static_cast<uint8_t>(*pos);
    uint8_t highbits = first_byte >> 4;
    n_remain = lookup[highbits] - 1;

    if (n_remain < 0) {
      // invalid sequence, abort
      code_points.clear();
      code_points.push_back(0);
      return std::make_pair(std::move(code_points), partial_utf8{0, n_remain});
    }

    uint8_t mask = static_cast<uint8_t>((1 << (7 - n_remain)) - 1);
    value = first_byte & mask;

    ++pos;
    while (*pos != 0 && n_remain > 0) {
      value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
      ++pos;
      --n_remain;
    }
    if (n_remain == 0) {
      code_points.push_back(value);
    }
  }
  code_points.push_back(0);

  return std::make_pair(std::move(code_points), partial_utf8{value, n_remain});
}

static bool is_digit_char(char c) { return '0' <= c && c <= '9'; }

static bool is_word_char(char c) {
  return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

// error messages quote the rest of the source: keep them short
static std::string at_src(const char* src) {
  std::string s(src);
  if (s.size() > 48) s = s.substr(0, 48) + "...";
  return s;
}

static std::pair<uint32_t, const char*> parse_hex(const char* src, int size) {
  const char* pos = src;
  const char* end = src + size;
  uint32_t value = 0;
  for (; pos < end && *pos; pos++) {
    value <<= 4;
    char c = *pos;
    if ('a' <= c && c <= 'f') {
      value += c - 'a' + 10;
    } else if ('A' <= c && c <= 'F') {
      value += c - 'A' + 10;
    } else if ('0' <= c && c <= '9') {
      value += c - '0';
    } else {
      break;
    }
  }
  if (pos != end) {
    throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + at_src(src));
  }
  return std::make_pair(value, pos);
}

static const char* parse_space(const char* src, bool newline_ok) {
  const char* pos = src;
  while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
    if (*pos == '#') {
      while (*pos && *pos != '\r' && *pos != '\n') {
        pos++;
      }
    } else {
      pos++;
    }
  }
  return pos;
}

static const char* parse_name(const char* src) {
  const char* pos = src;
  while (is_word_char(*pos)) {
    pos++;
  }
  if (pos == src) {
    throw std::runtime_error(std::string("expecting name at ") + at_src(src));
  }
  return pos;
}

static const char* parse_int(const char* src) {
  const char* pos = src;
  while (is_digit_char(*pos)) {
    pos++;
  }
  if (pos == src) {
    throw std::runtime_error(std::string("expecting integer at ") + at_src(src));
  }
  return pos;
}

static std::pair<uint32_t, const char*> parse_char(const char* src) {
  if (*src == '\\') {
    switch (src[1]) {
      case 'x': return parse_hex(src + 2, 2);
      case 'u': return parse_hex(src + 2, 4);
      case 'U': return parse_hex(src + 2, 8);
      case 't': return std::make_pair('\t', src + 2);
      case 'r': return std::make_pair('\r', src + 2);
      case 'n': return std::make_pair('\n', src + 2);
      case '\\':
      case '"':
      case '[':
      case ']':
        return std::make_pair(src[1], src + 2);
      default:
        throw std::runtime_error(std::string("unknown escape at ") + at_src(src));
    }
  } else if (*src) {
    return decode_utf8(src);
  }
  throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char*> parse_token(const token_resolver& resolve, const char* src) {
  const char* pos = src;
  if (*pos != '<') {
    throw std::runtime_error(std::string("expecting '<' at ") + at_src(pos));
  }
  pos++;

  // Parse <[id]>
  if (*pos == '[') {
    pos++;
    const char* int_end = parse_int(pos);
    uint32_t token_id = static_cast<uint32_t>(std::stoul(std::string(pos, int_end - pos)));
    pos = int_end;
    if (*pos != ']') {
      throw std::runtime_error(std::string("expecting ']' at ") + at_src(pos));
    }
    pos++;
    if (*pos != '>') {
      throw std::runtime_error(std::string("expecting '>' at ") + at_src(pos));
    }
    pos++;
    return std::make_pair(token_id, pos);
  }

  if (!resolve) {
    throw std::runtime_error(std::string("no vocab to parse token at ") + at_src(src));
  }

  // Parse <token>: the whole text including the brackets must be one token
  while (*pos != 0 && *pos != '>') {
    pos++;
  }
  if (*pos != '>') {
    throw std::runtime_error(std::string("expecting '>' at ") + at_src(pos));
  }
  pos++;

  const std::string text(src, pos - src);
  const int32_t id = resolve(text);
  if (id < 0) {
    throw std::runtime_error("invalid token '" + text + "'");
  }
  return std::make_pair(static_cast<uint32_t>(id), pos);
}

static bool is_char_element(element elem) {
  switch (elem.type) {
    case GRETYPE_CHAR: return true;
    case GRETYPE_CHAR_NOT: return true;
    case GRETYPE_CHAR_ALT: return true;
    case GRETYPE_CHAR_RNG_UPPER: return true;
    case GRETYPE_CHAR_ANY: return true;
    default: return false;
  }
}

static void print_grammar_char(FILE* file, uint32_t c) {
  if (0x20 <= c && c <= 0x7f) {
    fprintf(file, "%c", static_cast<char>(c));
  } else {
    // cop out of encoding UTF-8
    fprintf(file, "<U+%04X>", c);
  }
}

static void print_rule(FILE* file, uint32_t rule_id, const rule& r, const std::map<uint32_t, std::string>& symbol_id_names) {
  if (r.empty() || r.back().type != GRETYPE_END) {
    throw std::runtime_error("malformed rule, does not end with GRETYPE_END: " + std::to_string(rule_id));
  }
  fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
  for (size_t i = 0, end = r.size() - 1; i < end; i++) {
    element elem = r[i];
    switch (elem.type) {
      case GRETYPE_END:
        throw std::runtime_error("unexpected end of rule: " + std::to_string(rule_id) + "," + std::to_string(i));
      case GRETYPE_ALT: fprintf(file, "| "); break;
      case GRETYPE_RULE_REF: fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str()); break;
      case GRETYPE_CHAR:
        fprintf(file, "[");
        print_grammar_char(file, elem.value);
        break;
      case GRETYPE_CHAR_NOT:
        fprintf(file, "[^");
        print_grammar_char(file, elem.value);
        break;
      case GRETYPE_CHAR_RNG_UPPER:
        if (i == 0 || !is_char_element(r[i - 1])) {
          throw std::runtime_error("GRETYPE_CHAR_RNG_UPPER without preceding char: " + std::to_string(rule_id) + "," +
                                   std::to_string(i));
        }
        fprintf(file, "-");
        print_grammar_char(file, elem.value);
        break;
      case GRETYPE_CHAR_ALT:
        if (i == 0 || !is_char_element(r[i - 1])) {
          throw std::runtime_error("GRETYPE_CHAR_ALT without preceding char: " + std::to_string(rule_id) + "," +
                                   std::to_string(i));
        }
        print_grammar_char(file, elem.value);
        break;
      case GRETYPE_CHAR_ANY: fprintf(file, "."); break;
      case GRETYPE_TOKEN: fprintf(file, "<[%u]> ", elem.value); break;
      case GRETYPE_TOKEN_NOT: fprintf(file, "!<[%u]> ", elem.value); break;
    }
    if (is_char_element(elem)) {
      switch (r[i + 1].type) {
        case GRETYPE_CHAR_ALT:
        case GRETYPE_CHAR_RNG_UPPER:
        case GRETYPE_CHAR_ANY:
          break;
        default:
          fprintf(file, "] ");
      }
    }
  }
  fprintf(file, "\n");
}

//
// parser
//

uint32_t parser::get_symbol_id(const char* src, size_t len) {
  uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
  auto result = symbol_ids.emplace(std::string(src, len), next_id);
  return result.first->second;
}

uint32_t parser::generate_symbol_id(const std::string& base_name) {
  uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
  symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
  return next_id;
}

void parser::add_rule(uint32_t rule_id, const rule& r) {
  if (rules_.size() <= rule_id) {
    rules_.resize(rule_id + 1);
  }
  rules_[rule_id] = r;
}

const char* parser::parse_alternates(const char* src, const std::string& rule_name, uint32_t rule_id, bool is_nested) {
  rule r;
  const char* pos = parse_sequence(src, rule_name, r, is_nested);
  while (*pos == '|') {
    r.push_back({GRETYPE_ALT, 0});
    pos = parse_space(pos + 1, true);
    pos = parse_sequence(pos, rule_name, r, is_nested);
  }
  r.push_back({GRETYPE_END, 0});
  add_rule(rule_id, r);
  return pos;
}

const char* parser::parse_sequence(const char* src, const std::string& rule_name, rule& r, bool is_nested) {
  size_t last_sym_start = r.size();
  const char* pos = src;
  uint64_t n_prev_rules = 1;

  // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
  // (though it's technically the same as -1 now)
  auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
    bool no_max = max_times == UINT64_MAX;
    if (last_sym_start == r.size()) {
      throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + at_src(pos));
    }

    // apply transformation to previous symbol (last_sym_start to end) according to
    // the following rewrite rules:
    // S{m,n} --> S S S (m times) S'(n-m)
    //            S'(x)   ::= S S'(x-1) |
    //            (... n-m definitions of these S' rules ...)
    //            S'(1)   ::= S |
    // S{m,} -->  S S S (m times) S'
    //            S'     ::= S S' |
    // S*     --> S{0,}
    //        --> S'     ::= S S' |
    // S+     --> S{1,}
    //        --> S S'
    //            S'     ::= S S' |
    // S?     --> S{0,1}
    //        --> S'
    //            S'     ::= S |

    rule prev_rule(r.begin() + static_cast<std::ptrdiff_t>(last_sym_start), r.end());
    // Calculate the total number of rules that will be generated by this repetition
    uint64_t total_rules = 1;  // Start with 1 for the original rule
    if (!no_max && max_times > 0) {
      total_rules = max_times;
    } else if (min_times > 0) {
      total_rules = min_times;
    }

    if (n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD) {
      throw std::runtime_error(
          "number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, "
          "please reduce the number of repetitions or rule complexity");
    }

    if (min_times == 0) {
      r.resize(last_sym_start);
    } else {
      // Repeat the previous elements (min_times - 1) times
      for (uint64_t i = 1; i < min_times; i++) {
        r.insert(r.end(), prev_rule.begin(), prev_rule.end());
      }
    }

    uint32_t last_rec_rule_id = 0;
    auto n_opt = no_max ? 1 : max_times - min_times;

    rule rec_rule(prev_rule);
    for (uint64_t i = 0; i < n_opt; i++) {
      rec_rule.resize(prev_rule.size());
      uint32_t rec_rule_id = generate_symbol_id(rule_name);
      if (i > 0 || no_max) {
        rec_rule.push_back({GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
      }
      rec_rule.push_back({GRETYPE_ALT, 0});
      rec_rule.push_back({GRETYPE_END, 0});
      add_rule(rec_rule_id, rec_rule);
      last_rec_rule_id = rec_rule_id;
    }
    if (n_opt > 0) {
      r.push_back({GRETYPE_RULE_REF, last_rec_rule_id});
    }
    n_prev_rules *= total_rules;
    if (n_prev_rules < 1) throw std::logic_error("gbnf: repetition count overflow");
  };

  while (*pos) {
    if (*pos == '"') {  // literal string
      pos++;
      last_sym_start = r.size();
      n_prev_rules = 1;
      while (*pos != '"') {
        if (!*pos) {
          throw std::runtime_error("unexpected end of input");
        }
        auto char_pair = parse_char(pos);
        pos = char_pair.second;
        r.push_back({GRETYPE_CHAR, char_pair.first});
      }
      pos = parse_space(pos + 1, is_nested);
    } else if (*pos == '[') {  // char range(s)
      pos++;
      gretype start_type = GRETYPE_CHAR;
      if (*pos == '^') {
        pos++;
        start_type = GRETYPE_CHAR_NOT;
      }
      last_sym_start = r.size();
      n_prev_rules = 1;
      while (*pos != ']') {
        if (!*pos) {
          throw std::runtime_error("unexpected end of input");
        }
        auto char_pair = parse_char(pos);
        pos = char_pair.second;
        gretype type = last_sym_start < r.size() ? GRETYPE_CHAR_ALT : start_type;

        r.push_back({type, char_pair.first});
        if (pos[0] == '-' && pos[1] != ']') {
          if (!pos[1]) {
            throw std::runtime_error("unexpected end of input");
          }
          auto endchar_pair = parse_char(pos + 1);
          pos = endchar_pair.second;
          r.push_back({GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
        }
      }
      pos = parse_space(pos + 1, is_nested);
    } else if (*pos == '<' || *pos == '!') {  // token
      auto type = GRETYPE_TOKEN;
      if (*pos == '!') {  // token inverse
        type = GRETYPE_TOKEN_NOT;
        pos++;
      }
      auto token_pair = parse_token(resolve_token, pos);
      const char* token_end = token_pair.second;
      last_sym_start = r.size();
      n_prev_rules = 1;
      r.push_back({type, token_pair.first});
      pos = parse_space(token_end, is_nested);
    } else if (is_word_char(*pos)) {  // rule reference
      const char* name_end = parse_name(pos);
      uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
      pos = parse_space(name_end, is_nested);
      last_sym_start = r.size();
      n_prev_rules = 1;
      r.push_back({GRETYPE_RULE_REF, ref_rule_id});
    } else if (*pos == '(') {  // grouping
      // parse nested alternates into synthesized rule
      pos = parse_space(pos + 1, true);
      uint32_t n_rules_before = static_cast<uint32_t>(symbol_ids.size());
      uint32_t sub_rule_id = generate_symbol_id(rule_name);
      pos = parse_alternates(pos, rule_name, sub_rule_id, true);
      n_prev_rules = std::max(1u, static_cast<uint32_t>(symbol_ids.size()) - n_rules_before);
      last_sym_start = r.size();
      // output reference to synthesized rule
      r.push_back({GRETYPE_RULE_REF, sub_rule_id});
      if (*pos != ')') {
        throw std::runtime_error(std::string("expecting ')' at ") + at_src(pos));
      }
      pos = parse_space(pos + 1, is_nested);
    } else if (*pos == '.') {  // any char
      last_sym_start = r.size();
      n_prev_rules = 1;
      r.push_back({GRETYPE_CHAR_ANY, 0});
      pos = parse_space(pos + 1, is_nested);
    } else if (*pos == '*') {
      pos = parse_space(pos + 1, is_nested);
      handle_repetitions(0, UINT64_MAX);
    } else if (*pos == '+') {
      pos = parse_space(pos + 1, is_nested);
      handle_repetitions(1, UINT64_MAX);
    } else if (*pos == '?') {
      pos = parse_space(pos + 1, is_nested);
      handle_repetitions(0, 1);
    } else if (*pos == '{') {
      pos = parse_space(pos + 1, is_nested);

      if (!is_digit_char(*pos)) {
        throw std::runtime_error(std::string("expecting an int at ") + at_src(pos));
      }
      const char* int_end = parse_int(pos);
      uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
      pos = parse_space(int_end, is_nested);

      uint64_t max_times = UINT64_MAX;  // default: no max limit

      if (*pos == '}') {
        max_times = min_times;
        pos = parse_space(pos + 1, is_nested);
      } else if (*pos == ',') {
        pos = parse_space(pos + 1, is_nested);

        if (is_digit_char(*pos)) {
          const char* int_end2 = parse_int(pos);
          max_times = std::stoull(std::string(pos, int_end2 - pos));
          pos = parse_space(int_end2, is_nested);
        }

        if (*pos != '}') {
          throw std::runtime_error(std::string("expecting '}' at ") + at_src(pos));
        }
        pos = parse_space(pos + 1, is_nested);
      } else {
        throw std::runtime_error(std::string("expecting ',' at ") + at_src(pos));
      }
      bool has_max = max_times != UINT64_MAX;
      if (min_times > MAX_REPETITION_THRESHOLD || (has_max && max_times > MAX_REPETITION_THRESHOLD)) {
        throw std::runtime_error(
            std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
      }
      handle_repetitions(min_times, max_times);
    } else {
      break;
    }
  }
  return pos;
}

const char* parser::parse_rule(const char* src) {
  const char* name_end = parse_name(src);
  const char* pos = parse_space(name_end, false);
  size_t name_len = name_end - src;
  uint32_t rule_id = get_symbol_id(src, name_len);
  const std::string name(src, name_len);

  if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
    throw std::runtime_error(std::string("expecting ::= at ") + at_src(pos));
  }
  pos = parse_space(pos + 3, true);

  pos = parse_alternates(pos, name, rule_id, false);

  if (*pos == '\r') {
    pos += pos[1] == '\n' ? 2 : 1;
  } else if (*pos == '\n') {
    pos++;
  } else if (*pos) {
    throw std::runtime_error(std::string("expecting newline or end at ") + at_src(pos));
  }
  return parse_space(pos, true);
}

bool parser::parse(const char* src) {
  try {
    const char* pos = parse_space(src, true);
    while (*pos) {
      pos = parse_rule(pos);
    }
    // Validate the state to ensure that all rules are defined
    for (const auto& r : rules_) {
      if (r.empty()) {
        // name the missing rule: it is referenced but never defined
        for (const auto& kv : symbol_ids) {
          if (kv.second < rules_.size() && rules_[kv.second].empty()) {
            throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
          }
        }
        throw std::runtime_error("Undefined rule");
      }
      for (const auto& elem : r) {
        if (elem.type == GRETYPE_RULE_REF) {
          // Ensure that the rule at that location exists
          if (elem.value >= rules_.size() || rules_[elem.value].empty()) {
            // Get the name of the rule that is missing
            for (const auto& kv : symbol_ids) {
              if (kv.second == elem.value) {
                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
              }
            }
            throw std::runtime_error("Undefined rule");
          }
        }
      }
    }
  } catch (const std::exception& err) {
    error = err.what();
    rules_.clear();
    return false;
  }
  return true;
}

void parser::print(FILE* file) const {
  try {
    std::map<uint32_t, std::string> symbol_id_names;
    for (const auto& kv : symbol_ids) {
      symbol_id_names[kv.second] = kv.first;
    }
    for (size_t i = 0, end = rules_.size(); i < end; i++) {
      print_rule(file, static_cast<uint32_t>(i), rules_[i], symbol_id_names);
    }
  } catch (const std::exception& err) {
    fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
  }
}

//
// matching
//

// returns true iff pos points to the end of one of the definitions of a rule
bool is_end_of_sequence(const element* pos) {
  switch (pos->type) {
    case GRETYPE_END: return true;
    case GRETYPE_ALT: return true;
    default: return false;
  }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
std::pair<bool, const element*> match_char(const element* pos, const uint32_t chr) {
  bool found = false;
  bool is_positive_char = pos->type == GRETYPE_CHAR || pos->type == GRETYPE_CHAR_ANY;

  if (!is_positive_char && pos->type != GRETYPE_CHAR_NOT) throw std::logic_error("gbnf: match_char on a non-char");

  do {
    if (pos[1].type == GRETYPE_CHAR_RNG_UPPER) {
      // inclusive range, e.g. [a-z]
      found = found || (pos->value <= chr && chr <= pos[1].value);
      pos += 2;
    } else if (pos->type == GRETYPE_CHAR_ANY) {
      // Any character matches "."
      found = true;
      pos += 1;
    } else {
      // exact char match, e.g. [a] or "a"
      found = found || pos->value == chr;
      pos += 1;
    }
  } while (pos->type == GRETYPE_CHAR_ALT);

  return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
bool match_partial_char(const element* pos, const partial_utf8 partial) {
  bool is_positive_char = pos->type == GRETYPE_CHAR || pos->type == GRETYPE_CHAR_ANY;
  if (!is_positive_char && pos->type != GRETYPE_CHAR_NOT) throw std::logic_error("gbnf: match_partial_char on a non-char");

  uint32_t partial_value = partial.value;
  int n_remain = partial.n_remain;

  // invalid sequence or 7-bit char split across 2 bytes (overlong)
  if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
    return false;
  }

  // range of possible code points this partial UTF-8 sequence could complete to
  uint32_t low = partial_value << (n_remain * 6);
  uint32_t high = low | ((1u << (n_remain * 6)) - 1);

  if (low == 0) {
    if (n_remain == 2) {
      low = 1 << 11;
    } else if (n_remain == 3) {
      low = 1 << 16;
    }
  }

  do {
    if (pos[1].type == GRETYPE_CHAR_RNG_UPPER) {
      // inclusive range, e.g. [a-z]
      if (pos->value <= high && low <= pos[1].value) {
        return is_positive_char;
      }
      pos += 2;
    } else if (pos->type == GRETYPE_CHAR_ANY) {
      // Any character matches "."
      return true;
    } else {
      // exact char match, e.g. [a] or "a"
      if (low <= pos->value && pos->value <= high) {
        return is_positive_char;
      }
      pos += 1;
    }
  } while (pos->type == GRETYPE_CHAR_ALT);

  return !is_positive_char;
}

// VoltaXceed: classify the completions [low, high] of a partial sequence against the char range at pos. Exact for
// negated sets (a completion matches [^...] unless every code point of [low, high] is excluded).
partial_match classify_partial_char(const element* pos, const partial_utf8 partial) {
  const bool is_positive_char = pos->type == GRETYPE_CHAR || pos->type == GRETYPE_CHAR_ANY;
  if (!is_positive_char && pos->type != GRETYPE_CHAR_NOT) throw std::logic_error("gbnf: classify_partial_char on a non-char");
  const uint32_t partial_value = partial.value;
  const int n_remain = partial.n_remain;
  if (n_remain <= 0 || (n_remain == 1 && partial_value < 2)) return partial_match::none;
  uint32_t low = partial_value << (n_remain * 6);
  const uint32_t high = low | ((1u << (n_remain * 6)) - 1);
  if (low == 0) {
    if (n_remain == 2) {
      low = 1 << 11;
    } else if (n_remain == 3) {
      low = 1 << 16;
    }
  }
  // the set's ranges clipped to [low, high]
  std::pair<uint32_t, uint32_t> buf[16];
  std::vector<std::pair<uint32_t, uint32_t>> more;
  size_t n = 0;
  auto add = [&](uint32_t a, uint32_t b) {
    if (b < low || a > high) return;
    std::pair<uint32_t, uint32_t> r{std::max(a, low), std::min(b, high)};
    if (n < 16) buf[n++] = r; else more.push_back(r);
  };
  do {
    if (pos[1].type == GRETYPE_CHAR_RNG_UPPER) {
      add(pos->value, pos[1].value);
      pos += 2;
    } else if (pos->type == GRETYPE_CHAR_ANY) {
      add(0, 0xFFFFFFFFu);
      pos += 1;
    } else {
      add(pos->value, pos->value);
      pos += 1;
    }
  } while (pos->type == GRETYPE_CHAR_ALT);
  for (size_t i = 0; i < n; ++i) more.push_back(buf[i]);
  if (more.empty()) return is_positive_char ? partial_match::none : partial_match::all;
  std::sort(more.begin(), more.end());
  // does the union cover [low, high]?
  uint64_t next = low;  // first code point not yet covered
  for (const auto& r : more) {
    if (r.first > next) break;
    next = std::max<uint64_t>(next, static_cast<uint64_t>(r.second) + 1);
  }
  const bool covered = next > high;
  if (is_positive_char) return covered ? partial_match::all : partial_match::some;
  return covered ? partial_match::none : partial_match::some;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
bool match_token(const element* pos, const int32_t token) {
  if (pos->type == GRETYPE_TOKEN) {
    return pos->value == static_cast<uint32_t>(token);
  }
  if (pos->type == GRETYPE_TOKEN_NOT) {
    return pos->value != static_cast<uint32_t>(token);
  }
  throw std::logic_error("gbnf: match_token on a non-token");
}

// True iff at least one valid non-NUL, non-surrogate Unicode scalar ([0x01, 0xD7FF] or [0xE000, 0x10FFFF])
// satisfies the GRETYPE_CHAR / GRETYPE_CHAR_NOT terminal starting at `pos`.
static bool char_elem_satisfiable(const element* pos) {
  if (!pos) return false;
  if (pos->type == GRETYPE_CHAR_ANY) return true;
  if (pos->type != GRETYPE_CHAR && pos->type != GRETYPE_CHAR_NOT) return true;
  const bool is_pos = (pos->type == GRETYPE_CHAR);
  std::pair<uint32_t, uint32_t> buf[16];
  std::vector<std::pair<uint32_t, uint32_t>> more;
  size_t n = 0;
  auto add_range = [&](uint32_t lo, uint32_t hi) {
    if (lo > hi) return;
    if (n < 16) buf[n++] = {lo, hi};
    else more.emplace_back(lo, hi);
  };
  const element* cur = pos;
  do {
    if (cur[1].type == GRETYPE_CHAR_RNG_UPPER) {
      add_range(cur->value, cur[1].value);
      cur += 2;
    } else {
      add_range(cur->value, cur->value);
      cur += 1;
    }
  } while (cur->type == GRETYPE_CHAR_ALT);
  if (is_pos) {
    auto hits = [](const std::pair<uint32_t, uint32_t>& r) {
      return (r.first <= 0xD7FFu && r.second >= 0x01u) ||
             (r.first <= 0x10FFFFu && r.second >= 0xE000u);
    };
    for (size_t i = 0; i < n; ++i) {
      if (hits(buf[i])) return true;
    }
    for (const auto& r : more) {
      if (hits(r)) return true;
    }
    return false;
  }
  more.insert(more.end(), buf, buf + n);
  if (more.empty()) return true;
  std::sort(more.begin(), more.end());
  auto covers = [&](uint32_t a, uint32_t b) {
    uint64_t next = a;
    for (const auto& r : more) {
      if (r.second < next) continue;
      if (r.first > next) return false;
      next = static_cast<uint64_t>(r.second) + 1;
      if (next > b) return true;
    }
    return next > b;
  };
  return !(covers(0x01u, 0xD7FFu) && covers(0xE000u, 0x10FFFFu));
}

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
void advance_stack(const compiled& g, const stack& st, stacks& new_stacks) {
  std::vector<stack> todo;
  todo.push_back(st);

  auto stack_cmp = [](const stack& a, const stack& b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                        [](const element* pa, const element* pb) {
                                          return pa < pb;  // Compare pointer addresses
                                        });
  };

  std::set<stack, decltype(stack_cmp)> seen(stack_cmp);

  while (!todo.empty()) {
    stack curr_stack = std::move(todo.back());
    todo.pop_back();

    if (seen.find(curr_stack) != seen.end()) {
      continue;
    }
    seen.insert(curr_stack);

    if (curr_stack.empty()) {
      if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
        new_stacks.emplace_back(std::move(curr_stack));
      }
      continue;
    }

    const element* pos = curr_stack.back();

    switch (pos->type) {
      case GRETYPE_RULE_REF: {
        const element* subpos = g.rule_start(pos->value);
        do {
          // init new stack without the top (pos)
          stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
          if (!is_end_of_sequence(pos + 1)) {
            // if this rule ref is followed by another element, add that to stack
            next_stack.push_back(pos + 1);
          }
          if (!is_end_of_sequence(subpos)) {
            // if alternate is nonempty, add to stack
            next_stack.push_back(subpos);
          }
          todo.push_back(std::move(next_stack));
          while (!is_end_of_sequence(subpos)) {
            // scan to end of alternate def
            subpos++;
          }
          if (subpos->type == GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            subpos++;
          } else {
            break;
          }
        } while (true);
        break;
      }
      case GRETYPE_CHAR:
      case GRETYPE_CHAR_NOT:
        if (!char_elem_satisfiable(pos)) {
          break;
        }
        [[fallthrough]];
      case GRETYPE_CHAR_ANY:
      case GRETYPE_TOKEN:
      case GRETYPE_TOKEN_NOT:
        if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
          // only add the stack if it's not a duplicate of one we already have
          new_stacks.emplace_back(std::move(curr_stack));
        }
        break;
      default:
        // end of alternate (END, ALT) or middle of char range (CHAR_ALT, CHAR_RNG_UPPER); stack should never be left
        // on those
        throw std::logic_error("gbnf: stack left on a non-terminal position");
    }
  }
}

static bool detect_left_recursion(const rules& rs, size_t rule_index, std::vector<bool>* rules_visited,
                                  std::vector<bool>* rules_in_progress, std::vector<bool>* rules_may_be_empty) {
  if ((*rules_in_progress)[rule_index]) {
    return true;
  }

  (*rules_in_progress)[rule_index] = true;

  const rule& r = rs[rule_index];

  // First check if the rule might produce the empty string. This could be done combined with the second
  // step but it's more readable as two steps.
  bool at_rule_start = true;
  for (size_t i = 0; i < r.size(); i++) {
    if (is_end_of_sequence(&r[i])) {
      if (at_rule_start) {
        (*rules_may_be_empty)[rule_index] = true;
        break;
      }
      at_rule_start = true;
    } else {
      at_rule_start = false;
    }
  }

  // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
  // be empty)
  bool recurse_into_nonterminal = true;
  for (size_t i = 0; i < r.size(); i++) {
    if (r[i].type == GRETYPE_RULE_REF && recurse_into_nonterminal) {
      if (detect_left_recursion(rs, static_cast<size_t>(r[i].value), rules_visited, rules_in_progress,
                                rules_may_be_empty)) {
        return true;
      }
      if (!((*rules_may_be_empty)[static_cast<size_t>(r[i].value)])) {
        recurse_into_nonterminal = false;
      }
    } else if (is_end_of_sequence(&r[i])) {
      recurse_into_nonterminal = true;
    } else {
      recurse_into_nonterminal = false;
    }
  }

  (*rules_in_progress)[rule_index] = false;
  (*rules_visited)[rule_index] = true;

  return false;
}

void accept_chr(const compiled& g, const stack& st, uint32_t chr, stacks& new_stacks) {
  if (st.empty()) {
    return;
  }

  const element* pos = st.back();

  // ignore if this turns into a token
  if (pos->type == GRETYPE_TOKEN || pos->type == GRETYPE_TOKEN_NOT) {
    return;
  }

  auto match = match_char(pos, chr);
  if (match.first) {
    stack new_stack(st.begin(), st.end() - 1);
    if (!is_end_of_sequence(match.second)) {
      new_stack.push_back(match.second);
    }
    advance_stack(g, new_stack, new_stacks);
  }
}

void accept_matched_chr(const compiled& g, const stack& st, stacks& new_stacks) {
  if (st.empty()) {
    return;
  }
  const element* pos = st.back();
  if (pos->type == GRETYPE_TOKEN || pos->type == GRETYPE_TOKEN_NOT) {
    return;
  }
  const element* after = match_char(pos, 0).second;
  stack new_stack(st.begin(), st.end() - 1);
  if (!is_end_of_sequence(after)) {
    new_stack.push_back(after);
  }
  advance_stack(g, new_stack, new_stacks);
}

//
// compile (llama_grammar_init_impl without the vocab and trigger parts)
//

std::unique_ptr<compiled> compile(const std::string& src, const std::string& root, const token_resolver& resolve) {
  parser p;
  p.resolve_token = resolve;
  if (!p.parse(src.c_str())) {
    throw std::runtime_error("grammar parse error: " + p.error);
  }
  if (p.rules_.empty()) {
    throw std::runtime_error("grammar parse error: no rules");
  }
  // Ensure that the grammar contains the start symbol
  const auto it = p.symbol_ids.find(root);
  if (it == p.symbol_ids.end()) {
    throw std::runtime_error("grammar does not contain a '" + root + "' symbol");
  }

  const size_t n_rules = p.rules_.size();

  // Check for left recursion
  std::vector<bool> rules_visited(n_rules);
  std::vector<bool> rules_in_progress(n_rules);
  std::vector<bool> rules_may_be_empty(n_rules);
  for (size_t i = 0; i < n_rules; i++) {
    if (rules_visited[i]) {
      continue;
    }
    if (detect_left_recursion(p.rules_, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
      std::string name = std::to_string(i);
      for (const auto& kv : p.symbol_ids)
        if (kv.second == i) name = kv.first;
      throw std::runtime_error("unsupported grammar, left recursion detected for nonterminal '" + name + "'");
    }
  }

  // flatten the rules into one block (each rule keeps its END)
  auto g = std::make_unique<compiled>();
  size_t total = 0;
  for (const auto& r : p.rules_) total += r.size();
  g->elems.reserve(total);
  g->rule_off.resize(n_rules);
  for (size_t i = 0; i < n_rules; i++) {
    g->rule_off[i] = static_cast<uint32_t>(g->elems.size());
    g->elems.insert(g->elems.end(), p.rules_[i].begin(), p.rules_[i].end());
  }
  g->root = it->second;
  g->symbol_ids = std::move(p.symbol_ids);

  // loop over alternates of start rule to build initial stacks
  const element* pos = g->rule_start(g->root);
  do {
    stack st;
    if (!is_end_of_sequence(pos)) {
      // if alternate is nonempty, add to stack
      st.push_back(pos);
    }
    advance_stack(*g, st, g->start);
    while (!is_end_of_sequence(pos)) {
      // scan to end of alternate def
      pos++;
    }
    if (pos->type == GRETYPE_ALT) {
      // there's another alternate def of this rule to process
      pos++;
    } else {
      break;
    }
  } while (true);
  return g;
}

}  // namespace vx::gbnf
