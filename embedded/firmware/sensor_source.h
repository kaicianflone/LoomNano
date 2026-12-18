/*
 * Copyright 2026 Kai Cianflone.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Qw/ST I2C sensor discovery & adapter interface (GP12=SDA, GP13=SCL on Tiny 2350).
 * Supports clean detection of common 3/6-axis IMUs (MPU6050/MPU6500 @ 0x68/0x69,
 * LIS3DH @ 0x18/0x19, LSM6DS3/LSM6DSO @ 0x6A/0x6B) and falls back cleanly to
 * USB serial replay mode when no external I2C sensor is attached.
 */
#ifndef SENSOR_SOURCE_H
#define SENSOR_SOURCE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "board_tiny2350.h"

typedef enum {
    SENSOR_DRIVER_NONE = 0,
    SENSOR_DRIVER_MPU6050 = 1,
    SENSOR_DRIVER_LIS3DH = 2,
    SENSOR_DRIVER_LSM6DS = 3,
} SensorDriverKind;

typedef struct {
    bool initialized;
    SensorDriverKind driver;
    uint8_t i2c_addr;
    uint8_t whoami;
    uint8_t found_addrs[16];
    uint8_t found_count;
} SensorBusStatus;

static inline bool i2c_read_reg(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
    int w = i2c_write_timeout_us(TINY_I2C_INST, addr, &reg, 1, true, 5000);
    if (w != 1) return false;
    int r = i2c_read_timeout_us(TINY_I2C_INST, addr, buf, len, false, 5000);
    return (r == (int)len);
}

static inline bool i2c_write_reg(uint8_t addr, uint8_t reg, uint8_t val) {
    uint8_t pkt[2] = {reg, val};
    return i2c_write_timeout_us(TINY_I2C_INST, addr, pkt, 2, false, 5000) == 2;
}

static inline void sensor_bus_init_and_scan(SensorBusStatus *st) {
    memset(st, 0, sizeof(*st));
    i2c_init(TINY_I2C_INST, 400 * 1000);
    gpio_set_function(TINY_I2C_SDA, GPIO_FUNC_I2C);
    gpio_set_function(TINY_I2C_SCL, GPIO_FUNC_I2C);
    gpio_pull_up(TINY_I2C_SDA);
    gpio_pull_up(TINY_I2C_SCL);
    sleep_ms(5);

    for (uint8_t addr = 0x08; addr <= 0x77; addr++) {
        uint8_t dummy = 0;
        int ret = i2c_read_timeout_us(TINY_I2C_INST, addr, &dummy, 1, false, 2000);
        if (ret >= 0 && st->found_count < 16) {
            st->found_addrs[st->found_count++] = addr;
        }
    }
    st->initialized = true;

    /* Probe known IMU WHO_AM_I registers */
    uint8_t who = 0;
    for (uint8_t i = 0; i < st->found_count; i++) {
        uint8_t a = st->found_addrs[i];
        if ((a == 0x68 || a == 0x69) && i2c_read_reg(a, 0x75, &who, 1) && (who == 0x68 || who == 0x70 || who == 0x71)) {
            st->driver = SENSOR_DRIVER_MPU6050;
            st->i2c_addr = a;
            st->whoami = who;
            i2c_write_reg(a, 0x6B, 0x00); /* Wake from sleep */
            return;
        }
        if ((a == 0x18 || a == 0x19) && i2c_read_reg(a, 0x0F, &who, 1) && who == 0x33) {
            st->driver = SENSOR_DRIVER_LIS3DH;
            st->i2c_addr = a;
            st->whoami = who;
            i2c_write_reg(a, 0x20, 0x47); /* 50 Hz, XYZ enabled */
            return;
        }
        if ((a == 0x6A || a == 0x6B) && i2c_read_reg(a, 0x0F, &who, 1) && (who == 0x69 || who == 0x6A || who == 0x6C)) {
            st->driver = SENSOR_DRIVER_LSM6DS;
            st->i2c_addr = a;
            st->whoami = who;
            i2c_write_reg(a, 0x10, 0x30); /* 52 Hz, +/-2g */
            return;
        }
    }
}

/* Read one 3-axis accelerometer sample in Q12 g units (4096 = 1.0g). */
static inline bool sensor_read_accel_q12(const SensorBusStatus *st, int32_t out_q12[3]) {
    uint8_t raw[6];
    if (st->driver == SENSOR_DRIVER_MPU6050) {
        if (!i2c_read_reg(st->i2c_addr, 0x3B, raw, 6)) return false;
        for (int c = 0; c < 3; c++) {
            int16_t v = (int16_t)((raw[2 * c] << 8) | raw[2 * c + 1]);
            out_q12[c] = (int32_t)v >> 2; /* 16384 LSB/g -> 4096 Q12/g */
        }
        return true;
    }
    if (st->driver == SENSOR_DRIVER_LIS3DH) {
        if (!i2c_read_reg(st->i2c_addr, 0x28 | 0x80, raw, 6)) return false;
        for (int c = 0; c < 3; c++) {
            int16_t v = (int16_t)((raw[2 * c + 1] << 8) | raw[2 * c]);
            out_q12[c] = (int32_t)v >> 2; /* +/-2g left-justified 16384 LSB/g */
        }
        return true;
    }
    if (st->driver == SENSOR_DRIVER_LSM6DS) {
        if (!i2c_read_reg(st->i2c_addr, 0x28, raw, 6)) return false;
        for (int c = 0; c < 3; c++) {
            int16_t v = (int16_t)((raw[2 * c + 1] << 8) | raw[2 * c]);
            out_q12[c] = (int32_t)v >> 2; /* +/-2g 16384 LSB/g */
        }
        return true;
    }
    return false;
}

#endif /* SENSOR_SOURCE_H */
