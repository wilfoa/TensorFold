//! GLM's last-CTA split-K sum against its separate-launch bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const glue = glm.glue;

fn noSums(_: c.Shape) usize {
    return 0;
}

fn randomBf16(rng: std.Random, values: []u16) void {
    for (values) |*v| v.* = 0x3f00 | rng.uintLessThan(u16, 128);
}

const Split = struct {
    rig: rig_.Rig,
    set: glue.Set,
    f: cuda.Function,
    tiled: bool,
    wide: bool = true,
    ctl: ?cuda.Function = null,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    dx: u64 = 0,
    dw: u64 = 0,
    part: u64 = 0,
    ticket: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    fn spec(self: *const Split) c.Spec {
        return .{
            .name = if (self.tiled)
                (if (self.wide) "cuda glm d32 split-K fp32" else "cuda glm d32 split-K bf16")
            else
                (if (self.wide) "cuda glm decode split-K fp32" else "cuda glm decode split-K bf16"),
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .replaces = "tf_glm_bmm_* plus tf_glm_slice_sum's bytes",
            .nan = .{ .stated = "the separate launch's fp32 slice order and final conversion are the oracle" },
            .tiles = .{ .{ .size = 8 }, .{ .size = 128 }, .{ .size = 4096 } },
            .served = &.{.{ .rows = 8, .n = 128, .k = 4096 }},
        };
    }

    pub fn kernel(self: *Split) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.ctl != null) .shapes else null };
    }

    const vt = g.hooks(Split);

    pub fn deinit(self: *Split) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.w);
        self.rig.deinit();
    }

    fn sk(self: *const Split) usize {
        return glm.mm.splitK(self.shape.n, self.shape.k);
    }

    fn outBytes(self: *const Split) usize {
        return self.shape.rows * self.shape.n * if (self.wide) 4 else 2;
    }

    pub fn prepare(self: *Split, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows != 8 or shape.n != 128 or shape.k != 4096) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.w);
        self.shape = shape;
        self.x = try a.alloc(u16, shape.rows * shape.k);
        self.w = try a.alloc(u16, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        randomBf16(rng, self.x);
        randomBf16(rng, self.w);
        if (fill == .nonfinite) {
            self.x[0] = 0x7fc0;
            self.w[0] = 0xff80;
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.part = try self.rig.scratch(self.sk() * shape.rows * shape.n * 4);
        self.ticket = try self.rig.scratch(glue.ticket_bytes);
        self.out = try self.rig.output(self.outBytes());
        self.base = try self.rig.scratch(self.outBytes());
        return true;
    }

    fn launch(self: *Split, out: u64, tickets: u64) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ self.dx, self.dw, out, self.part }) |v| a.add(v);
        for ([_]usize{ self.shape.rows, self.shape.k, self.shape.n, self.shape.k }) |v| a.add(@as(i64, @intCast(v)));
        a.add(@as(c_int, @intCast(self.sk())));
        a.add(@as(c_int, @intFromBool(self.wide)));
        a.add(tickets);
        const tiles = if (self.tiled) (self.shape.n + 31) / 32 else (self.shape.n + 63) / 64;
        const row_tiles = (self.shape.rows + 15) / 16;
        const grid = .{
            .x = @as(u32, @intCast(row_tiles)),
            .y = @as(u32, @intCast(tiles)),
            .z = @as(u32, @intCast(self.sk())),
        };
        try cuda.launch.launch(
            self.f,
            .{ .grid = grid, .block = .{ .x = 128 } },
            self.rig.s,
            &a,
        );
    }

    pub fn run(self: *Split) !void {
        try self.launch(self.out, self.ticket);
        if (self.ctl) |ctl| {
            var a: cuda.Args = .{};
            a.add(self.out);
            try cuda.launch.launch(ctl, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Split) ![]const u8 {
        try self.launch(self.base, 0);
        try glue.sliceSum(
            self.set,
            self.rig.s,
            self.part,
            self.base,
            self.shape.rows * self.shape.n,
            self.sk(),
            self.wide,
        );
        return self.rig.bytes(self.base, self.outBytes());
    }

    pub fn count(self: *Split) usize {
        return self.outBytes();
    }

    pub fn reference(_: *Split, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Split, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| return try std.fmt.bufPrint(
            &self.msg,
            "byte {d} of {d} differs from the BMM plus sliceSum launches",
            .{ at, got.len },
        );
        return null;
    }
};

pub const Set = struct {
    splits: [5]Split,

    pub fn init(
        gpu: @import("check.zig").Gpu,
        stream: cuda.Stream,
        fns: *const glue.Kernels,
        ctl: cuda.Function,
    ) Set {
        const set: glue.Set = .{ .glue = fns };
        const rig: rig_.Rig = .{ .gpu = gpu, .s = stream };
        return .{
            .splits = .{
                .{ .rig = rig, .set = set, .f = fns.bmm_decode, .tiled = false },
                .{ .rig = rig, .set = set, .f = fns.bmm_d32s1, .tiled = true },
                .{ .rig = rig, .set = set, .f = fns.bmm_decode, .tiled = false, .wide = false },
                .{ .rig = rig, .set = set, .f = fns.bmm_d32s1, .tiled = true, .wide = false },
                .{ .rig = rig, .set = set, .f = fns.bmm_decode, .tiled = false, .ctl = ctl },
            },
        };
    }

    pub fn append(self: *Set, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        for (&self.splits) |*s| try kernels.append(a, s.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (&self.splits) |*s| s.deinit();
    }
};
