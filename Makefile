CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra
all: profile schedule
profile: kernels.hpp profile.cpp
	$(CXX) $(CXXFLAGS) profile.cpp -o $@
schedule: kernels.hpp schedule.cpp
	$(CXX) $(CXXFLAGS) schedule.cpp -o $@
arm:
	$(ZIG) c++ -target aarch64-linux-musl -O3 -std=c++17 -static -ffp-contract=off profile.cpp -o profile.arm
	$(ZIG) c++ -target aarch64-linux-musl -O3 -std=c++17 -static -ffp-contract=off schedule.cpp -o schedule.arm

meter_run: meter_run.cpp schedule.cpp kernels.hpp
	$(CXX) $(CXXFLAGS) meter_run.cpp -o $@
