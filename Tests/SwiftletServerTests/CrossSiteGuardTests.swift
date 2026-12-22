import Foundation
import Testing
@testable import SwiftletServer

/// The cross-site guard: a foreign `Origin` or a non-loopback `Host` is
/// refused by name from the request head, before any body byte is decoded.
/// Without it, a web page anywhere can run generations on this server (a
/// text/plain POST is a "simple" CORS request — no preflight runs, and CORS
/// only gates reading the reply), and DNS rebinding reaches it through an
/// attacker-controlled hostname that resolves to 127.0.0.1.
@Suite struct CrossSiteGuardTests {
    // MARK: Origin

    @Test func foreignOriginIsRefusedByName() {
        let refusal = crossSiteRefusal(origin: "https://evil.example", host: nil)
        #expect(refusal?.status == .forbidden)
        #expect(refusal?.description.contains("Origin \"https://evil.example\"") == true,
                "the refusal must name the origin")
    }

    /// Sandboxed iframes and file: pages send the literal "null" — a foreign
    /// page, not an absent header.
    @Test func nullOriginIsRefused() {
        let refusal = crossSiteRefusal(origin: "null", host: nil)
        #expect(refusal?.status == .forbidden)
        #expect(refusal?.description.contains("\"null\"") == true)
    }

    /// Native clients (curl, SDKs) send no Origin; nothing changes for them.
    @Test func absentOriginIsUntouched() {
        #expect(crossSiteRefusal(origin: nil, host: nil) == nil)
        #expect(crossSiteRefusal(origin: "", host: nil) == nil)
    }

    /// A page served from this machine's loopback (a local UI) stays allowed,
    /// in every loopback spelling and with or without a port.
    @Test func loopbackOriginsAreAllowed() {
        for origin in [
            "http://127.0.0.1:8080", "http://127.0.0.1", "http://localhost:3000",
            "https://localhost", "http://[::1]:8443", "http://127.1.2.3:9000",
            "http://LOCALHOST:8080",
        ] {
            #expect(crossSiteRefusal(origin: origin, host: nil) == nil,
                    "\(origin) is this machine's own loopback")
        }
    }

    @Test func subdomainTricksDoNotPass() {
        for origin in [
            "http://localhost.evil.example", "http://127.0.0.1.evil.example",
            "http://evil.example?localhost", "http://notlocalhost",
        ] {
            #expect(crossSiteRefusal(origin: origin, host: nil) != nil,
                    "\(origin) must be refused")
        }
    }

    // MARK: Host (DNS rebinding)

    @Test func foreignHostIsRefusedByName() {
        let refusal = crossSiteRefusal(origin: nil, host: "attacker.example")
        #expect(refusal?.status == .forbidden)
        #expect(refusal?.description.contains("Host \"attacker.example\"") == true,
                "the refusal must name the host")
        #expect(crossSiteRefusal(origin: nil, host: "attacker.example:8080") != nil)
    }

    @Test func loopbackHostsAreAllowed() {
        for host in [
            "127.0.0.1:8080", "127.0.0.1", "localhost:8080", "localhost",
            "[::1]:8080", "[::1]", "127.0.0.53:8080", "LocalHost:8080",
        ] {
            #expect(crossSiteRefusal(origin: nil, host: host) == nil,
                    "Host \(host) is this server's own name")
        }
    }

    /// Open WebUI in Docker (INSTALL.md) reaches the server as
    /// host.docker.internal; Podman's name is host.containers.internal.
    @Test func containerHostAliasesAreAllowed() {
        for host in [
            "host.docker.internal:8080", "host.docker.internal",
            "Host.Docker.Internal:8080", "host.containers.internal:8080",
        ] {
            #expect(crossSiteRefusal(origin: nil, host: host) == nil,
                    "Host \(host) is how a container reaches this Mac")
        }
        // Only the exact names, not a lookalike an attacker could register.
        #expect(crossSiteRefusal(origin: nil, host: "host.docker.internal.evil.example") != nil)
        #expect(crossSiteRefusal(origin: nil, host: "evilhost.docker.internal") != nil)
        // The alias is a Host allowance only, never a trusted Origin.
        #expect(crossSiteRefusal(origin: "http://host.docker.internal:3000", host: nil) != nil)
    }

    /// HTTP/1.0 clients may send no Host at all; that is not a rebinding.
    @Test func absentHostIsUntouched() {
        #expect(crossSiteRefusal(origin: nil, host: nil) == nil)
        #expect(crossSiteRefusal(origin: nil, host: "") == nil)
    }

    /// A public IP literal is not loopback even though it is numeric.
    @Test func numericNonLoopbackHostIsRefused() {
        #expect(crossSiteRefusal(origin: nil, host: "192.168.1.10:8080") != nil)
        #expect(crossSiteRefusal(origin: nil, host: "128.0.0.1") != nil)
        #expect(crossSiteRefusal(origin: nil, host: "127.0.0.999") != nil)
    }

    // MARK: helpers

    @Test func hostPortSplitKeepsIPv6Brackets() {
        #expect(hostWithoutPort("[::1]:8080") == "[::1]")
        #expect(hostWithoutPort("[::1]") == "[::1]")
        #expect(hostWithoutPort("localhost:8080") == "localhost")
        #expect(hostWithoutPort("localhost") == "localhost")
        #expect(hostWithoutPort("127.0.0.1:8") == "127.0.0.1")
    }

    @Test func bothHeadersAreChecked() {
        // A loopback Origin does not excuse a foreign Host, nor the reverse.
        #expect(crossSiteRefusal(origin: "http://localhost:8080", host: "attacker.example") != nil)
        #expect(crossSiteRefusal(origin: "https://evil.example", host: "127.0.0.1:8080") != nil)
        #expect(crossSiteRefusal(origin: "http://localhost:8080", host: "127.0.0.1:8080") == nil)
    }
}
