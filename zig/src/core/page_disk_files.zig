//! Checked page and cut files, published atomically; called only by the page tier's I/O worker.
const std = @import("std");
const sys = @import("sys");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const dirs = @import("lanes").learned_dirs;
const disk = @import("lanes").learned_disk;
pub const a = std.heap.page_allocator;
pub const magic: u32 = 0x50474431;
pub const Limits = struct { cap: u64, daily: u64, floor: u64, staging: u64 = 1 << 30, reads: u64 = 16 << 30 };
pub const Reason = enum { no_page, key_mismatch, budget, corrupt, io };
pub const Data = struct {
    bytes: file.Stage,
    len: usize,
    meta: []u8,
    at: u32,
    pub fn deinit(d: *Data) void {
        a.free(d.bytes);
        a.free(d.meta);
    }
};
extern "c" fn flock(c_int, c_int) c_int;

pub fn mkdir(path: [:0]const u8) !void {
    const tmp = try a.dupeSentinel(u8, path, 0);
    defer a.free(tmp);
    for (tmp[1..], 1..) |c, i| if (c == '/') {
        tmp[i] = 0;
        _ = sys.c.mkdir(tmp.ptr, 0o700);
        tmp[i] = '/';
    };
    const rc = sys.c.mkdir(tmp.ptr, 0o700);
    if (rc != 0 and sys.c.errno(rc) != .EXIST) return error.PageDiskDirectory;
}
pub fn read(dir: []const u8, name: chain.Name, kind: file.Kind, page: u32, max: u64) !Data {
    var path: [1400]u8 = undefined;
    const p = try file.path(&path, dir, &chain.hex(name), if (kind == .block) ".pblk" else ".pst", false);
    const probe = sys.c.open(p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
    if (probe < 0) return if (sys.c.errno(probe) == .NOENT) error.NoPage else error.PageDiskRead;
    _ = sys.c.close(probe);
    var o = file.open(p, kind, null) catch return error.Corrupt;
    defer o.close();
    if (!std.mem.eql(u8, &name, &o.trailer.name) or o.trailer.block != page or o.trailer.flags != magic) return error.KeyMismatch;
    if (o.trailer.payload > max or o.trailer.meta > max - o.trailer.payload) return error.Budget;
    const bytes = try file.stage(a, o.trailer.payload);
    errdefer a.free(bytes);
    const data = file.payload(&o, bytes) catch return error.Corrupt;
    const meta = file.meta(&o, a) catch return error.Corrupt;
    return .{ .bytes = bytes, .len = data.len, .meta = meta, .at = o.trailer.at };
}
pub fn reason(err: anyerror) Reason {
    return switch (err) {
        error.NoPage => .no_page,
        error.KeyMismatch => .key_mismatch,
        error.Budget => .budget,
        error.Corrupt, error.RowsRead, error.RowsHash => .corrupt,
        else => .io,
    };
}
const Day = extern struct { day: u64, bytes: u64 };
fn day() u64 {
    var t: sys.c.timespec = undefined;
    if (sys.c.clock_gettime(sys.c.CLOCK.REALTIME, &t) != 0 or t.sec < 0) return 0;
    return @as(u64, @intCast(t.sec)) / 86400;
}

pub fn write(root: [:0]const u8, dir: [:0]const u8, limits: Limits, name: chain.Name, kind: file.Kind, page: u32, at: u32, payload: []const u8, meta: []const u8, nonce: u64) !void {
    if (@import("builtin").os.tag == .windows) return error.PageDiskPlatform;
    // The root lock also protects the shared daily counter and cap across page-tier processes.
    var path: [1400]u8 = undefined;
    const lock_path = try std.fmt.bufPrintSentinel(&path, "{s}/page-tier.lock", .{root}, 0);
    const fd = sys.c.open(lock_path, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0o600));
    if (fd < 0) return error.PageDiskLock;
    defer _ = sys.c.close(fd);
    if (flock(fd, 2) != 0) return error.PageDiskLock;
    defer _ = flock(fd, 8);
    if (read(dir, name, kind, page, payload.len + meta.len)) |old_| {
        var old = old_;
        defer old.deinit();
        if (old.len == payload.len and old.at == at and std.mem.eql(u8, old.bytes[0..old.len], payload) and std.mem.eql(u8, old.meta, meta)) return;
    } else |_| {}
    const needed = try std.math.add(u64, payload.len + meta.len, @sizeOf(file.Trailer));
    if (needed > limits.cap -| try dirs.total(root)) return error.Budget;
    var admission: disk.Admission = .{ .floor = limits.floor };
    if (admission.reserve(dir, needed) != .ready) return error.Budget;
    const used_path = try std.fmt.bufPrintSentinel(&path, "{s}/written", .{root}, 0);
    const used_fd = sys.c.open(used_path, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0o600));
    if (used_fd < 0) return error.PageDiskBudget;
    defer _ = sys.c.close(used_fd);
    var used: Day = .{ .day = day(), .bytes = 0 };
    var previous: Day = undefined;
    const size = sys.c.lseek(used_fd, 0, sys.c.SEEK.END);
    if (size != 0) {
        if (size != @sizeOf(Day) or sys.c.pread(used_fd, std.mem.asBytes(&previous), @sizeOf(Day), 0) != @sizeOf(Day) or previous.day > used.day) return error.Budget;
        if (previous.day == used.day) used = previous;
    }
    if (needed > limits.daily -| used.bytes) return error.Budget;
    // Charge before publication: a failed/torn write may consume budget, never grant extra writes.
    used.bytes += needed;
    if (sys.c.pwrite(used_fd, std.mem.asBytes(&used), @sizeOf(Day), 0) != @sizeOf(Day) or sys.c.fsync(used_fd) != 0) return error.PageDiskBudget;
    var w = try file.Writer.openUnique(dir, &chain.hex(name), if (kind == .block) ".pblk" else ".pst", nonce);
    defer w.abort();
    try w.append(payload);
    _ = try w.finish(.{ .kind = @backingInt(kind), .flags = magic, .name = name, .payload = 0, .payload_hash = 0, .block = page, .at = at }, &.{meta}, true);
}
