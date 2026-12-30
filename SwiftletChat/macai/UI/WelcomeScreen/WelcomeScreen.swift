//
//  WelcomeScreen.swift
//  macai
//
//  Created by Renat Notfullin on 25.03.2023.
//  Modified for Swiftlet Chat (see NOTICE).
//

import SwiftUI

struct WelcomeScreen: View {
    var chatsCount: Int
    var apiServiceIsPresent: Bool
    var customUrl: Bool
    let openPreferencesView: () -> Void
    let newChat: () -> Void

    var body: some View {
        GeometryReader { geometry in

            ZStack {
                // if new user, show beautiful welcome particles
                if chatsCount == 0 && !apiServiceIsPresent {
                    SceneKitParticlesView()
                        .edgesIgnoringSafeArea(.all)
                }

                VStack {
                    WelcomeIcon()
                        .padding(64)

                    VStack {
                        Text("Welcome to Swiftlet Chat").font(.title)
                        if !apiServiceIsPresent {
                            Text("To get started, please add at least one API Service in the settings")
                            if #available(macOS 14.0, *) {
                                SettingsLink {
                                    Text("Open Settings")
                                }
                            }
                            else {
                                Button("Open Settings") {
                                    openPreferencesView()
                                }
                            }
                        }
                        else {
                            if chatsCount == 0 {
                                Text("No chats were created yet. Create new one?")
                                Button("Create new chat") {
                                    newChat()
                                }
                            }
                            else {
                                Text("Select chat to get started, or create new one")
                            }

                        }
                    }
                    .padding(.bottom, 60)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

        }
    }
}

struct WelcomeIcon: View {
    @GestureState private var dragOffset = CGSize.zero

    var body: some View {
        let dragGesture = DragGesture(minimumDistance: 0)
            .updating($dragOffset) { value, state, transaction in
                state = value.translation
            }

        Image("WelcomeIcon")
            .resizable()
            .scaledToFit()
            .frame(maxWidth: 256, maxHeight: 256)
            .rotation3DEffect(
                Angle(degrees: Double(dragOffset.width / 60)),
                axis: (x: 0, y: 1, z: 0),
                anchor: .center,
                anchorZ: 0.0,
                perspective: 0.2
            )
            .rotation3DEffect(
                Angle(degrees: Double(-dragOffset.height / 60)),
                axis: (x: 1, y: 0, z: 0),
                anchor: .center,
                anchorZ: 0.0,
                perspective: 0.2
            )
            .gesture(dragGesture)
    }
}

struct WelcomeScreen_Previews: PreviewProvider {
    static var previews: some View {
        WelcomeScreen(chatsCount: 0, apiServiceIsPresent: true, customUrl: false, openPreferencesView: {}, newChat: {})
    }
}
