cmake_minimum_required(VERSION 3.13)

set(PICO_PLATFORM rp2350-arm-s)
set(PICO_BOARD pimoroni_tiny2350 CACHE STRING "Target RP2350 board")
option(LOOM_ENABLE_EXPERIMENTAL_OC "Allow optional non-stock 250 MHz / 1.15 V clock command (at user own risk)" OFF)
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(loomnano_embedded_starter_kit C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

function(add_loom_target TARGET_NAME APP_MODE)
    set(WEIGHT_SRCS ${ARGN})
    add_executable(${TARGET_NAME}
        starter_kit_main.c
        ../runtime/loom_embedded.c
        ${WEIGHT_SRCS}
    )
    target_compile_definitions(${TARGET_NAME} PRIVATE
        LOOM_APP_MODE=${APP_MODE}
        LOOM_MAX_D_MODEL=64
        LOOM_MAX_D_FF=80
        LOOM_MAX_LAYERS=4
        LOOM_MAX_CTX=48
        LOOM_ENABLE_EXPERIMENTAL_OC=$<BOOL:${LOOM_ENABLE_EXPERIMENTAL_OC}>
    )
    target_compile_options(${TARGET_NAME} PRIVATE
        -O3
        -funroll-loops
        -fno-tree-loop-distribute-patterns
        -Wall
        -Wextra
        -Wstack-usage=512
    )
    target_link_libraries(${TARGET_NAME}
        pico_stdlib
        pico_multicore
        hardware_adc
        hardware_clocks
        hardware_i2c
        hardware_pwm
        hardware_structs
        hardware_sync
        hardware_vreg
        m
    )
    pico_enable_stdio_usb(${TARGET_NAME} 1)
    pico_enable_stdio_uart(${TARGET_NAME} 0)
    pico_add_extra_outputs(${TARGET_NAME})
endfunction()

add_loom_target(loomnano_rgb_commands 1
    ../examples/rgb_commands/firmware/weights_rgb_int4.c
    ../examples/rgb_commands/firmware/weights_rgb_int8.c
)

add_loom_target(loomnano_sensor_anomaly 2
    ../examples/sensor_anomaly/firmware/weights_anomaly_int4.c
    ../examples/sensor_anomaly/firmware/weights_anomaly_int8.c
)

add_loom_target(loomnano_gesture_controller 3
    ../examples/gesture_controller/firmware/weights_gesture_int4.c
    ../examples/gesture_controller/firmware/weights_gesture_int8.c
)

add_loom_target(loomnano_starter_demo 4
    ../examples/rgb_commands/firmware/weights_rgb_int4.c
    ../examples/sensor_anomaly/firmware/weights_anomaly_int4.c
    ../examples/gesture_controller/firmware/weights_gesture_int4.c
)
