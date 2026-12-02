// Hole-free Earcut arithmetic/control-flow port from vendored Three.js.
// MIT licenses retained in reference/Three-LICENSE.txt and Earcut-LICENSE.txt.
#include "umr/earcut.hpp"
#include <algorithm>
#include <deque>
namespace umr {
namespace {
struct Node {
  int id;
  double x, y;
  Node *prev = nullptr, *next = nullptr;
};
double area(Node *p, Node *q, Node *r) {
  return (q->y - p->y) * (r->x - q->x) - (q->x - p->x) * (r->y - q->y);
}
bool equals(Node *a, Node *b) { return a->x == b->x && a->y == b->y; }
void remove(Node *p) {
  p->next->prev = p->prev;
  p->prev->next = p->next;
}
int sign(double x) { return x > 0 ? 1 : x < 0 ? -1 : 0; }
bool on_segment(Node *p, Node *q, Node *r) {
  return q->x <= std::max(p->x, r->x) && q->x >= std::min(p->x, r->x) &&
         q->y <= std::max(p->y, r->y) && q->y >= std::min(p->y, r->y);
}
bool intersects(Node *p, Node *q, Node *r, Node *s) {
  int a = sign(area(p, q, r)), b = sign(area(p, q, s)), c = sign(area(r, s, p)),
      d = sign(area(r, s, q));
  return (a != b && c != d) || (a == 0 && on_segment(p, r, q)) ||
         (b == 0 && on_segment(p, s, q)) || (c == 0 && on_segment(r, p, s)) ||
         (d == 0 && on_segment(r, q, s));
}
bool locally_inside(Node *a, Node *b) {
  return area(a->prev, a, a->next) < 0
             ? area(a, b, a->next) >= 0 && area(a, a->prev, b) >= 0
             : area(a, b, a->prev) < 0 || area(a, a->next, b) < 0;
}
bool polygon_intersects(Node *a, Node *b) {
  auto p = a;
  do {
    if (p->id != a->id && p->next->id != a->id && p->id != b->id &&
        p->next->id != b->id && intersects(p, p->next, a, b))
      return true;
    p = p->next;
  } while (p != a);
  return false;
}
bool middle_inside(Node *a, Node *b) {
  auto p = a;
  bool inside = false;
  double x = (a->x + b->x) / 2., y = (a->y + b->y) / 2.;
  do {
    if ((p->y > y) != (p->next->y > y) && p->next->y != p->y &&
        x < (p->next->x - p->x) * (y - p->y) / (p->next->y - p->y) + p->x)
      inside = !inside;
    p = p->next;
  } while (p != a);
  return inside;
}
bool diagonal(Node *a, Node *b) {
  return a->next->id != b->id && a->prev->id != b->id &&
         !polygon_intersects(a, b) &&
         ((locally_inside(a, b) && locally_inside(b, a) &&
           middle_inside(a, b) &&
           (area(a->prev, a, b->prev) != 0 || area(a, b->prev, b) != 0)) ||
          (equals(a, b) && area(a->prev, a, a->next) > 0 &&
           area(b->prev, b, b->next) > 0));
}
Node *filter(Node *start, Node *end = nullptr) {
  if (!start)
    return start;
  if (!end)
    end = start;
  auto p = start;
  bool again;
  do {
    again = false;
    if (equals(p, p->next) || area(p->prev, p, p->next) == 0) {
      remove(p);
      p = end = p->prev;
      if (p == p->next)
        break;
      again = true;
    } else
      p = p->next;
  } while (again || p != end);
  return end;
}
bool is_ear(Node *b) {
  auto a = b->prev, c = b->next;
  if (area(a, b, c) >= 0)
    return false;
  auto p = c->next;
  while (p != a) {
    bool inside =
        (c->x - p->x) * (a->y - p->y) >= (a->x - p->x) * (c->y - p->y) &&
        (a->x - p->x) * (b->y - p->y) >= (b->x - p->x) * (a->y - p->y) &&
        (b->x - p->x) * (c->y - p->y) >= (c->x - p->x) * (b->y - p->y);
    if (inside && area(p->prev, p, p->next) >= 0)
      return false;
    p = p->next;
  }
  return true;
}
struct Cutter {
  std::deque<Node> nodes;
  std::vector<std::array<int, 3>> triangles;
  Node *create(int i, double x, double y) {
    nodes.push_back({i, x, y});
    return &nodes.back();
  }
  Node *split_exact(Node *a, Node *b) {
    auto a2 = create(a->id, a->x, a->y), b2 = create(b->id, b->x, b->y),
         an = a->next, bp = b->prev;
    a->next = b;
    b->prev = a;
    a2->next = an;
    an->prev = a2;
    b2->next = a2;
    a2->prev = b2;
    bp->next = b2;
    b2->prev = bp;
    return b2;
  }
  Node *cure(Node *start) {
    auto p = start;
    do {
      auto a = p->prev, b = p->next->next;
      if (!equals(a, b) && intersects(a, p, p->next, b) &&
          locally_inside(a, b) && locally_inside(b, a)) {
        triangles.push_back({a->id, p->id, b->id});
        remove(p);
        remove(p->next);
        p = start = b;
      }
      p = p->next;
    } while (p != start);
    return filter(p);
  }
  void cut(Node *ear, int pass = 0) {
    if (!ear)
      return;
    auto stop = ear;
    while (ear->prev != ear->next) {
      auto prev = ear->prev, next = ear->next;
      if (is_ear(ear)) {
        triangles.push_back({prev->id, ear->id, next->id});
        remove(ear);
        ear = next->next;
        stop = next->next;
        continue;
      }
      ear = next;
      if (ear == stop) {
        if (!pass)
          cut(filter(ear), 1);
        else if (pass == 1)
          cut(cure(filter(ear)), 2);
        else
          split_cut(ear);
        break;
      }
    }
  }
  void split_cut(Node *start) {
    auto a = start;
    do {
      auto b = a->next->next;
      while (b != a->prev) {
        if (a->id != b->id && diagonal(a, b)) {
          auto c = split_exact(a, b);
          a = filter(a, a->next);
          c = filter(c, c->next);
          cut(a);
          cut(c);
          return;
        }
        b = b->next;
      }
      a = a->next;
    } while (a != start);
  }
};
} // namespace
std::vector<std::array<int, 3>>
earcut_polygon(const std::vector<std::array<double, 2>> &p) {
  if (p.size() < 3)
    return {};
  Cutter c;
  double sum = 0;
  for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++)
    sum += (p[j][0] - p[i][0]) * (p[i][1] + p[j][1]);
  Node *last = nullptr;
  auto insert = [&](size_t i) {
    auto n = c.create(i, p[i][0], p[i][1]);
    if (!last)
      n->prev = n->next = n;
    else {
      n->next = last->next;
      n->prev = last;
      last->next->prev = n;
      last->next = n;
    }
    last = n;
  };
  if (sum > 0)
    for (size_t i = 0; i < p.size(); ++i)
      insert(i);
  else
    for (size_t i = p.size(); i-- > 0;)
      insert(i);
  if (last && equals(last, last->next)) {
    remove(last);
    last = last->next;
  }
  c.cut(last);
  return c.triangles;
}
} // namespace umr
