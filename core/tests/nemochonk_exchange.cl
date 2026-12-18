// First word of the previous receive carries the sequence. Restore the sender
// bit for this card, then advance one round. The first round starts from USM.
kernel void produce(global const uint *previous, uint flip, global uint *out) {
    uint i = get_global_id(0);
    out[i] = (*previous ^ flip) + (1u << 15) + i;
}

// Keep both reads even in the local control, where both arguments are the same.
kernel void consume(global volatile const uint *own, global volatile const uint *incoming, global uint2 *seen) {
    uint i = get_global_id(0);
    seen[i] = (uint2)(own[i], incoming[i]);
}
