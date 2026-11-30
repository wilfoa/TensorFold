//! GLM's last-CTA split-K sum and fused router/select/plan against their separate-launch bytes.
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
        self.ticket = try self.rig.scratch(glm.b16.ticket_bytes);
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
            .{ .grid = grid, .block = .{ .x = 128 }, .shared = if (self.tiled) 6144 else 0 },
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

const Route = struct {
    rig: rig_.Rig,
    set: glue.Set,
    router: cuda.grouped.Router,
    ctl: ?cuda.Function = null,
    factored: bool = false,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    bias: []f32 = &.{},
    dx: u64 = 0,
    dw: u64 = 0,
    dbias: u64 = 0,
    part: u64 = 0,
    ticket: u64 = 0,
    outs: [6]u64 = @splat(0),
    base: [6]u64 = @splat(0),
    want: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    fn spec(self: *const Route) c.Spec {
        return .{
            .name = if (self.factored) "cuda glm fused route plan64" else "cuda glm fused route plan16",
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .replaces = "tf_glm_router_tile, tf_glm_slice_sum, tf_glm_topk and tf_experts::plan_kernel",
            .nan = .{ .stated = "the separate launches' sigmoid, lower-id tie, shared slot " ++
                "and plan bytes are the oracle" },
            .tiles = .{ .{ .size = 8, .step = 104, .min = 1 }, .{ .size = 288 }, .{ .size = 4096 } },
            .served = &.{
                .{ .rows = 1, .n = 288, .k = 4096 },
                .{ .rows = 8, .n = 288, .k = 4096 },
                .{ .rows = 112, .n = 288, .k = 4096 },
            },
        };
    }

    pub fn kernel(self: *Route) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.ctl != null) .shapes else null };
    }

    const vt = g.hooks(Route);

    pub fn deinit(self: *Route) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.w);
        a.free(self.bias);
        self.want.deinit(a);
        self.rig.deinit();
    }

    fn slots() usize {
        return glm.exl3.top_k + 1;
    }

    fn tile(self: *const Route) usize {
        return if (self.factored) glm.experts.staged_tile else glm.experts.tile;
    }

    fn sizes(self: *const Route) [6]usize {
        const pairs = self.shape.rows * slots();
        const items = cuda.grouped.maxItems(pairs, self.shape.n + 1, self.tile());
        return .{ self.shape.rows * self.shape.n * 4, pairs * 4, pairs * 4, pairs * 4, 3 * items * 4, 8 };
    }

    fn plan(self: *const Route, baseline: bool) cuda.grouped.Plan {
        const at = if (baseline) self.base else self.outs;
        return .{ .members = at[3], .items = at[4], .counts = at[5], .rank = 0, .hist = self.ticket };
    }

    pub fn prepare(self: *Route, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != 288 or shape.k != 4096 or shape.rows == 0 or shape.rows * slots() > cuda.grouped.small)
            return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.w);
        a.free(self.bias);
        self.shape = shape;
        self.x = try a.alloc(u16, shape.rows * shape.k);
        self.w = try a.alloc(u16, shape.n * shape.k);
        self.bias = try a.alloc(f32, shape.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        randomBf16(rng, self.x);
        randomBf16(rng, self.w);
        for (self.bias) |*v| v.* = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 16;
        if (fill == .nonfinite) {
            self.x[0] = 0x7fc0;
            self.w[0] = 0xff80;
            self.bias[0] = std.math.nan(f32);
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dw = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.dbias = try self.rig.input(std.mem.sliceAsBytes(self.bias));
        self.part = try self.rig.scratch(glue.router_ks * shape.rows * shape.n * 4);
        self.ticket = try self.rig.scratch(4);
        for (&self.outs, self.sizes()) |*o, n| o.* = try self.rig.output(n);
        for (&self.base, self.sizes()) |*o, n| o.* = try self.rig.scratch(n);
        return true;
    }

    pub fn run(self: *Route) !void {
        try self.rig.zero(self.outs[4], self.sizes()[4]);
        try glue.routerSelectPlan(
            self.set,
            self.rig.s,
            self.dx,
            self.shape.k,
            self.dw,
            self.outs[0],
            self.part,
            self.dbias,
            self.outs[1],
            self.outs[2],
            self.plan(false),
            self.shape.rows,
            self.shape.k,
            self.shape.n,
            glm.exl3.top_k,
            0.5,
            true,
            self.tile(),
        );
        if (self.ctl) |ctl| {
            var a: cuda.Args = .{};
            a.add(self.outs[3]);
            try cuda.launch.launch(ctl, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Route) ![]const u8 {
        try self.rig.zero(self.base[4], self.sizes()[4]);
        try glue.router(
            self.set,
            self.rig.s,
            self.dx,
            self.shape.k,
            self.dw,
            self.base[0],
            self.part,
            self.shape.rows,
            self.shape.k,
            self.shape.n,
        );
        try glue.select(
            self.set,
            self.rig.s,
            self.base[0],
            self.dbias,
            self.base[1],
            self.base[2],
            self.shape.rows,
            glm.exl3.top_k,
            self.shape.n,
            0.5,
            true,
            null,
        );
        try self.router.route(
            self.rig.s,
            self.base[1],
            self.shape.rows * slots(),
            self.shape.n + 1,
            self.tile(),
            self.plan(true),
        );
        self.want.clearRetainingCapacity();
        for (self.base, self.sizes()) |p, n| try self.want.appendSlice(self.rig.gpu.gpa, try self.rig.bytes(p, n));
        return self.want.items;
    }

    pub fn count(self: *Route) usize {
        var total: usize = 0;
        for (self.sizes()) |n| total += n;
        return total;
    }

    pub fn reference(_: *Route, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Route, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| return try std.fmt.bufPrint(
            &self.msg,
            "byte {d} of {d} differs from the four separate route launches",
            .{ at, got.len },
        );
        return null;
    }
};

pub const Set = struct {
    splits: [5]Split,
    routes: [3]Route,

    pub fn init(
        gpu: @import("check.zig").Gpu,
        stream: cuda.Stream,
        fns: *const glue.Kernels,
        router: cuda.grouped.Router,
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
            .routes = .{
                .{ .rig = rig, .set = set, .router = router },
                .{ .rig = rig, .set = set, .router = router, .factored = true },
                .{ .rig = rig, .set = set, .router = router, .ctl = ctl },
            },
        };
    }

    pub fn append(self: *Set, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        for (&self.splits) |*s| try kernels.append(a, s.kernel());
        for (&self.routes) |*r| try kernels.append(a, r.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (&self.splits) |*s| s.deinit();
        for (&self.routes) |*r| r.deinit();
    }
};
