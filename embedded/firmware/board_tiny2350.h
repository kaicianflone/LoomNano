/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Board support for Pimoroni Tiny 2350 Headered (RP2350A, 520 KiB SRAM, 4 MiB QSPI flash).
 * Verified against Pico SDK boards/pimoroni_tiny2350.h:
 *   - Onboard RGB LED (active-low, common-anode): R=GP18, G=GP19, B=GP20
 *   - User button: GP23
 *   - Qw/ST I2C0: SDA=GP12, SCL=GP13
 */
#ifndef BOARD_TINY2350_H
#define BOARD_TINY2350_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "hardware/adc.h"
#include "hardware/clocks.h"
#include "hardware/gpio.h"
#include "hardware/i2c.h"
#include "hardware/pwm.h"
#include "hardware/structs/qmi.h"
#include "hardware/vreg.h"
#include "pico/bootrom.h"
#include "pico/stdlib.h"

#define TINY_LED_R_PIN  18u
#define TINY_LED_G_PIN  19u
#define TINY_LED_B_PIN  20u
#define TINY_USER_SW    23u
#define TINY_I2C_INST   i2c0
#define TINY_I2C_SDA    12u
#define TINY_I2C_SCL    13u

/* Cortex-M33 DWT cycle counter */
#define BOARD_DEMCR      (*(volatile uint32_t *)0xE000EDFCu)
#define BOARD_DWT_CTRL   (*(volatile uint32_t *)0xE0001000u)
#define BOARD_DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)

static inline void board_dwt_enable(void) {
    BOARD_DEMCR |= (1u << 24);
    BOARD_DWT_CYCCNT = 0;
    BOARD_DWT_CTRL |= 1u;
}

static inline uint32_t board_dwt_now(void) {
    return BOARD_DWT_CYCCNT;
}

static inline void board_rgb_init(void) {
    const uint pins[3] = {TINY_LED_R_PIN, TINY_LED_G_PIN, TINY_LED_B_PIN};
    for (int i = 0; i < 3; i++) {
        gpio_set_function(pins[i], GPIO_FUNC_PWM);
        uint slice = pwm_gpio_to_slice_num(pins[i]);
        pwm_config cfg = pwm_get_default_config();
        pwm_config_set_wrap(&cfg, 255u);
        pwm_config_set_clkdiv(&cfg, 125.0f); /* ~4.7 kHz PWM at 150 MHz */
        pwm_init(slice, &cfg, true);
        /* Active-low: 255 = LED OFF */
        pwm_set_gpio_level(pins[i], 255u);
    }
}

/* Set RGB LED (0..255 per channel, scaled by brightness 0..100). */
static inline void board_rgb_set(uint8_t r, uint8_t g, uint8_t b, uint8_t brightness_pct) {
    if (brightness_pct > 100u) brightness_pct = 100u;
    uint16_t rr = ((uint16_t)r * (uint16_t)brightness_pct) / 100u;
    uint16_t gg = ((uint16_t)g * (uint16_t)brightness_pct) / 100u;
    uint16_t bb = ((uint16_t)b * (uint16_t)brightness_pct) / 100u;
    /* Active-low common-anode LED on Tiny 2350 */
    pwm_set_gpio_level(TINY_LED_R_PIN, (uint16_t)(255u - rr));
    pwm_set_gpio_level(TINY_LED_G_PIN, (uint16_t)(255u - gg));
    pwm_set_gpio_level(TINY_LED_B_PIN, (uint16_t)(255u - bb));
}

static inline float board_read_die_temp_c(void) {
    adc_select_input(4);
    uint16_t raw = adc_read();
    float v = (float)raw * (3.3f / 4096.0f);
    return 27.0f - (v - 0.706f) / 0.001721f;
}

static inline void board_print_clkinfo(const char *tag) {
    uint32_t fc_sys = frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS);
    uint32_t fc_ref = frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_REF);
    uint32_t timing = qmi_hw->m[0].timing;
    uint32_t clkdiv = timing & 0xFFu;
    float qspi_mhz = (clkdiv > 0) ? ((float)fc_sys / (1000.0f * (float)clkdiv)) : 0.0f;
    printf("CLKINFO %s {\"sdk_sys_hz\":%lu,\"fc0_sys_khz\":%lu,\"fc0_ref_khz\":%lu,"
           "\"qmi_m0_timing\":\"0x%08lx\",\"qmi_clkdiv\":%lu,\"qspi_sck_mhz\":%.3f,"
           "\"die_temp_c\":%.2f}\n",
           tag,
           (unsigned long)clock_get_hz(clk_sys),
           (unsigned long)fc_sys,
           (unsigned long)fc_ref,
           (unsigned long)timing,
           (unsigned long)clkdiv,
           (double)qspi_mhz,
           (double)board_read_die_temp_c());
}

/* Stock 150 MHz (1.10 V) is always supported. Experimental 250 MHz (1.15 V) is
 * disabled by default in public builds and requires -DLOOM_ENABLE_EXPERIMENTAL_OC=1
 * (exceeds RP2350 official specification; user assumes all hardware/warranty risk). */
#ifndef LOOM_ENABLE_EXPERIMENTAL_OC
#define LOOM_ENABLE_EXPERIMENTAL_OC 0
#endif

static inline bool board_set_clock_profile(uint32_t mhz) {
    if (mhz == 150u) {
        set_sys_clock_khz(150000u, true);
        vreg_set_voltage(VREG_VOLTAGE_1_10);
        sleep_ms(10);
        return true;
    }
#if LOOM_ENABLE_EXPERIMENTAL_OC
    if (mhz == 250u) {
        vreg_set_voltage(VREG_VOLTAGE_1_15);
        sleep_ms(10);
        return set_sys_clock_khz(250000u, true);
    }
#endif
    return false;
}

/* Paint unused Core 0 stack (Scratch Y: __StackOneTop .. real SP - 128) with canary.
 * Must be noinline and use hardware SP so -O3 never paints inside caller's frame. */
extern char __StackOneTop;
extern char __StackTop;

static void __attribute__((noinline)) board_stack_paint(void) {
    uintptr_t sp = 0;
    __asm__ volatile ("mov %0, sp" : "=r"(sp));
    uintptr_t lim = (uintptr_t)&__StackOneTop;
    if (sp <= lim + 128u) return;
    volatile uint32_t *p = (volatile uint32_t *)((lim + 3u) & ~3u);
    volatile uint32_t *end = (volatile uint32_t *)((sp - 128u) & ~3u);
    while (p < end) {
        *p++ = 0xA5A5A5A5u;
    }
}

static uint32_t __attribute__((noinline)) board_stack_peak_bytes(void) {
    uintptr_t lim = (uintptr_t)&__StackOneTop;
    uintptr_t top = (uintptr_t)&__StackTop;
    const volatile uint32_t *p = (const volatile uint32_t *)((lim + 3u) & ~3u);
    const volatile uint32_t *end = (const volatile uint32_t *)(top & ~3u);
    while (p < end && *p == 0xA5A5A5A5u) {
        p++;
    }
    return (uint32_t)(top - (uintptr_t)p);
}

#endif /* BOARD_TINY2350_H */
