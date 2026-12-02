Sin/cos and argument-reduction arithmetic extracted from Node v24.22.3 V8 `deps/v8/src/base/ieee754.cc`.

Source: https://github.com/nodejs/node/blob/v24.22.3/deps/v8/src/base/ieee754.cc

Upstream source SHA-256: 1bf999809d4c4c1d31ad5ff3578d32614796f159e08b9e7782560d017721a0c2

Changes: standalone namespace, std::bit_cast, removed V8 annotation macros and conditional wrapper. Original Sun/Google notices retained. This is native arithmetic, not a JS interpreter.
