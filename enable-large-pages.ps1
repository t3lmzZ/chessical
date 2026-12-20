<#
  enable-large-pages.ps1 - optional: lets Chessical put its hash table on 2 MB "large pages" (Windows)

  Why: with normal 4 KB pages nearly every hash table probe also misses the CPU's TLB (a 1 GB table spans 262144
  pages, the TLB holds about 2000), which adds a page walk to the memory access. With 2 MB pages the whole table
  fits in the TLB. Windows gives large pages only to accounts that have the "Lock pages in memory" user right
  (SeLockMemoryPrivilege). Windows Pro/Enterprise can grant it in secpol.msc; Windows Home has no secpol.msc, so
  this script sets the same right through the Windows LSA API.

  What it changes: one user right of one account (by default the account running the script). Nothing else. With
  it, that account's programs may lock memory so Windows can't page it out - that is all the right allows.

    .\enable-large-pages.ps1 -Status     shows whether the signed-in account has the right (no administrator needed)
    .\enable-large-pages.ps1             grants it          } in a PowerShell started with "Run as administrator",
    .\enable-large-pages.ps1 -Remove     takes it away again } then sign out and in again
    -Account NAME                        another account than the one running the script (e.g. if you elevate with
                                         a different administrator account than the one you play chess with)

  Afterwards Chessical prints "info string Hash 1024 MB, large pages yes" at start-up.
  If scripts are disabled on this PC:   powershell -ExecutionPolicy Bypass -File enable-large-pages.ps1 ...
#>
param([switch]$Remove, [switch]$Status, [string]$Account = "")

$right = "SeLockMemoryPrivilege"
if ($Status) {
    $has = (whoami /priv) -match $right
    if ($has) { Write-Host "This sign-in has '$right' (Lock pages in memory): large pages are available." }
    else { Write-Host "This sign-in does not have '$right' (Lock pages in memory). If you granted it, sign out and in again." }
    exit 0
}

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "Please run this in a PowerShell started with 'Run as administrator'." -ForegroundColor Red
    exit 1
}
if ($Account) { $sid = (New-Object Security.Principal.NTAccount($Account)).Translate([Security.Principal.SecurityIdentifier]) }
else { $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User; $Account = [Security.Principal.WindowsIdentity]::GetCurrent().Name }

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ChessicalLsa
{
    [StructLayout(LayoutKind.Sequential)]
    struct LSA_UNICODE_STRING { public ushort Length; public ushort MaximumLength; public IntPtr Buffer; }
    [StructLayout(LayoutKind.Sequential)]
    struct LSA_OBJECT_ATTRIBUTES { public int Length; public IntPtr RootDirectory; public IntPtr ObjectName; public uint Attributes; public IntPtr SecurityDescriptor; public IntPtr SecurityQualityOfService; }
    [DllImport("advapi32.dll")] static extern uint LsaOpenPolicy(IntPtr systemName, ref LSA_OBJECT_ATTRIBUTES attributes, uint access, out IntPtr policy);
    [DllImport("advapi32.dll")] static extern uint LsaAddAccountRights(IntPtr policy, byte[] sid, LSA_UNICODE_STRING[] rights, uint count);
    [DllImport("advapi32.dll")] static extern uint LsaRemoveAccountRights(IntPtr policy, byte[] sid, [MarshalAs(UnmanagedType.U1)] bool allRights, LSA_UNICODE_STRING[] rights, uint count);
    [DllImport("advapi32.dll")] static extern uint LsaClose(IntPtr policy);
    [DllImport("advapi32.dll")] static extern int LsaNtStatusToWinError(uint status);

    // returns 0 or a Win32 error code
    public static int Change(byte[] sid, string right, bool add)
    {
        var attributes = new LSA_OBJECT_ATTRIBUTES();
        attributes.Length = Marshal.SizeOf(typeof(LSA_OBJECT_ATTRIBUTES));
        IntPtr policy;
        uint status = LsaOpenPolicy(IntPtr.Zero, ref attributes, 0x10 | 0x800, out policy);   // POLICY_CREATE_ACCOUNT | POLICY_LOOKUP_NAMES
        if (status != 0) return LsaNtStatusToWinError(status);
        var rights = new LSA_UNICODE_STRING[1];
        rights[0].Buffer = Marshal.StringToHGlobalUni(right);
        rights[0].Length = (ushort)(right.Length * 2);
        rights[0].MaximumLength = (ushort)((right.Length + 1) * 2);
        try
        {
            status = add ? LsaAddAccountRights(policy, sid, rights, 1) : LsaRemoveAccountRights(policy, sid, false, rights, 1);
            return status == 0 ? 0 : LsaNtStatusToWinError(status);
        }
        finally { Marshal.FreeHGlobal(rights[0].Buffer); LsaClose(policy); }
    }
}
"@

$bytes = New-Object byte[] $sid.BinaryLength
$sid.GetBinaryForm($bytes, 0)
$err = [ChessicalLsa]::Change($bytes, $right, -not $Remove)
$what = if ($Remove) { "removed from" } else { "granted to" }
if ($err -eq 0) { Write-Host "'Lock pages in memory' ($right) $what $Account. Sign out and in again for it to take effect." }
elseif ($Remove -and $err -eq 2) { Write-Host "$Account did not have '$right' - nothing to remove." }
else { Write-Host ("Failed: Windows error {0} ({1})" -f $err, (New-Object ComponentModel.Win32Exception($err)).Message) -ForegroundColor Red; exit 1 }
