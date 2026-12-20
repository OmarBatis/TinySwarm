/* Trained INT8 MLP; external preprocessing uses documented physical scales. */
#ifndef TINYSWARM_POLICY_H
#define TINYSWARM_POLICY_H
#include <stdint.h>
#define TINYSWARM_INPUTS 12
#define TINYSWARM_OUTPUTS 3
#define TINYSWARM_PARAMETERS 1571
/* Input: round(clip(normalized_feature,-1,1)*127).
 * Output: signed values /127, multiplied by {4,4,3} m/s^2.
 * Inference buffers: two 32-byte activations plus int64 temporary values.
 * Preprocessing, safety filter and flight stabilization are outside this MLP. */
void tinyswarm_infer(const int8_t input[12], int8_t output[3]);
#endif
