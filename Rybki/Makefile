BUILD_DIR = build

all:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR) -j

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
