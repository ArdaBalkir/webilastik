Security configuration
======================

Outbound requests require HTTPS, port 443, public DNS addresses, and an exact
approved hostname. Only `data-proxy.ebrains.eu` is approved by default.
Set `WI2_ALLOWED_HTTP_HOSTS` to a comma-separated list of the actual storage
hostnames used by EBRAINS presigned URLs, plus any trusted external DZIP hosts.
Set this on both the compute server and HPC environment. Wildcards are not
supported. Bearer tokens are sent only to the exact data-proxy hostname.
Redirects are rejected; use canonical URLs. Ambient proxies and netrc credentials
are ignored. Network-level egress rules should also block private destinations
to cover DNS changes between validation and connection.

SSH uses strict host-key verification. Provision the verified HPC host key in
the allocator account's known_hosts before submitting jobs.

Workspaces are named from the verified preferred_username claim with a short
subject hash to avoid collisions; subject remains the authorization identity.
HPC annotations, logs, and cache live under
`/p/scratch/ebrains-0000003/wi2_users/<workspace>/`.
Compute temporary exports live under the OS temporary directory's
`webilastik/<workspace>/` directory. Each job keeps a unique suffix to support
concurrent submissions. Export status returns 404 for another user's job.
Jobs and classifiers are still held in memory and are lost on server restart.

These workspace directories improve organization and API ownership checks;
they do not isolate users from each other at the OS level when HPC jobs share
one Unix account. Use separate accounts or containers for that isolation.

Run regression tests with `python -m unittest backend.test_security -v`.
The current patch covers shell quoting, outbound URLs and credentials,
save-project authentication, export output filenames and status ownership.
JWT audience policy, query-string tokens, and comprehensive resource quotas
remain separate follow-up work.
