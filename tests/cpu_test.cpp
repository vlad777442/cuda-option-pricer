// Checks the CPU reference pricers against known values. Builds with g++ only, no GPU needed:
//   make cpu_test && ./cpu_test
#include <cmath>
#include <cstdio>
#include <thread>

#include "../cpu/reference.h"

static int failures = 0;
static void check(const char* what, double got, double want, double tol) {
  const bool ok = std::fabs(got - want) <= tol;
  std::printf("%-42s got %.6f  want %.6f  (tol %.1e)  %s\n", what, got, want, tol, ok ? "PASS" : "FAIL");
  failures += !ok;
}

int main() {
  const int threads = std::max(1u, std::thread::hardware_concurrency());

  // Black-Scholes textbook values (S=K=100, r=5%, sigma=20%, T=1)
  double c, p;
  cpu::bs_price(100, 100, 1, 0.05, 0.2, c, p);
  check("Black-Scholes call", c, 10.450584, 1e-5);
  check("Black-Scholes put", p, 5.573526, 1e-5);
  check("Put-call parity C - P = S - K e^-rT", c - p, 100 - 100 * std::exp(-0.05), 1e-10);

  // Monte Carlo European converges to Black-Scholes (4 standard errors)
  const auto pe = default_params<double>(1);
  const auto e = cpu::mc_european(pe, 1 << 22, threads);
  check("MC European vs Black-Scholes", e.price, c, 4 * e.std_error);

  // The geometric Asian closed form with 1 step must equal Black-Scholes
  check("Geometric Asian (1 step) == Black-Scholes", cpu::geometric_asian_call(pe), c, 1e-10);

  // MC geometric Asian vs its closed form (252 steps)
  const auto pa = default_params<double>(252);
  const auto as = cpu::mc_asian(pa, 1 << 16, threads);
  const double geo = cpu::geometric_asian_call(pa);
  check("MC geometric Asian vs closed form", as.geo.price, geo, 4 * as.geo.std_error);
  std::printf("MC arithmetic Asian (252 steps): %.5f +/- %.5f  (should sit just above geo %.5f)\n",
              as.arith.price, as.arith.std_error, geo);
  if (!(as.arith.price > geo)) {
    std::printf("FAIL: the arithmetic average is always >= the geometric one, so its price must be higher\n");
    ++failures;
  }

  std::printf(failures ? "\n%d FAILED\n" : "\nall CPU reference checks passed\n", failures);
  return failures != 0;
}
