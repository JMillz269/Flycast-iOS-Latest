/*
	Copyright 2021 flyinghead
	Copyright (c) 2014 Lounge Katt. All rights reserved.

	This file is part of Flycast.

	Flycast is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 2 of the License, or
	(at your option) any later version.

	Flycast is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
//
//  Created by Lounge Katt on 2/6/14.
//
#import "AppDelegate.h"
#import "FlycastViewController.h"
#import <AVFoundation/AVFoundation.h>

#include <mach/task.h>
#include <mach/mach_init.h>
#include "emulator.h"
#include "log/LogManager.h"
#include "cfg/option.h"
#include "ui/gui.h"
#include "oslib/i18n.h"

static bool emulatorRunning;

@implementation AppDelegate {
	NSURL *openedURL;
}

- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)launchOptions
{
	// Allow audio playing AND recording
	AVAudioSession *session = [AVAudioSession sharedInstance];
	NSError *error = nil;
	[session setCategory:AVAudioSessionCategoryAmbient
			 withOptions:AVAudioSessionCategoryOptionMixWithOthers | AVAudioSessionCategoryOptionDefaultToSpeaker
						| AVAudioSessionCategoryOptionAllowBluetooth | AVAudioSessionCategoryOptionAllowBluetoothA2DP
						| AVAudioSessionCategoryOptionAllowAirPlay
				   error:&error];
	if (error != nil)
		NSLog(@"AVAudioSession.setCategory:  %@", error);
	[session setActive:YES error:&error];
	if (error != nil)
		NSLog(@"AVAudioSession.setActive:  %@", error);

    if (getppid() != 1) {
        /* Make LLDB ignore EXC_BAD_ACCESS for debugging */
        task_set_exception_ports(mach_task_self(), EXC_MASK_BAD_ACCESS, MACH_PORT_NULL, EXCEPTION_DEFAULT, 0);
    }

    return YES;
}
							
- (void)applicationWillResignActive:(UIApplication *)application
{
    // Sent when the application is about to move from active to inactive state. This can occur for certain types of temporary interruptions (such as an incoming phone call or SMS message) or when the user quits the application and it begins the transition to the background state.
    // Use this method to pause ongoing tasks, disable timers, and throttle down OpenGL ES frame rates. Games should use this method to pause the game.
	emulatorRunning = emu.running();
	if (emulatorRunning)
	{
		try {
			emu.stop();
		} catch (const FlycastException& e) {
			emulatorRunning = false;
			emu.unloadGame();
		}
	}
}

- (void)applicationDidEnterBackground:(UIApplication *)application
{
    // Use this method to release shared resources, save user data, invalidate timers, and store enough application state information to restore your application to its current state in case it is terminated later. 
    // If your application supports background execution, this method is called instead of applicationWillTerminate: when the user quits.
	if (config::AutoSaveState && !settings.content.path.empty())
		dc_savestate(config::SavestateSlot);
}

- (void)applicationWillEnterForeground:(UIApplication *)application
{
    // Called as part of the transition from the background to the inactive state; here you can undo many of the changes made on entering the background.
}

- (void)applicationDidBecomeActive:(UIApplication *)application
{
    // Restart any tasks that were paused (or not yet started) while the application was inactive. If the application was previously in the background, optionally refresh the user interface.
	if (emulatorRunning)
	{
		emu.start();
		emulatorRunning = false;
	}
}

- (void)applicationWillTerminate:(UIApplication *)application
{
    // Called when the application is about to terminate. Save data if appropriate. See also applicationDidEnterBackground:.
	flycast_term();
	LogManager::Shutdown();
}

- (BOOL)application:(UIApplication *)application openURL:(nonnull NSURL *)url options:(nonnull NSDictionary<UIApplicationOpenURLOptionsKey,id> *)options
{
	if (!url.fileURL)
		return false;

	// Arcade archives (zip/7z) look up their parent sets in the folder they're in,
	// and copies iOS hands over (not opened in place) land in Documents/Inbox:
	// import both into Documents/ROMS so they work and stay in the game list.
	NSString *ext = url.pathExtension.lowercaseString;
	BOOL isArchive = [ext isEqualToString:@"zip"] || [ext isEqualToString:@"7z"];
	BOOL inPlace = [options[UIApplicationOpenURLOptionsOpenInPlaceKey] boolValue];
	BOOL inDocuments = iosIsInsideDocuments(url);
	BOOL inInbox = inDocuments && [url.path rangeOfString:@"/Inbox/"].location != NSNotFound;
	if ((isArchive && !inDocuments) || !inPlace || inInbox)
	{
		iosImportGames(@[url], !inPlace || inInbox, ^(NSArray<NSURL *> *imported, NSError *lastError) {
			if (imported.count > 0)
				gui_start_game(imported.firstObject.fileSystemRepresentation);
			else
				gui_error(std::string(i18n::T("Import failed:")) + "\n"
						  + (lastError != nil ? lastError.localizedDescription.UTF8String : url.lastPathComponent.UTF8String));
		});
		return true;
	}

	if (openedURL != nil)
	{
		[openedURL stopAccessingSecurityScopedResource];
		openedURL = nil;
	}
	if ([url startAccessingSecurityScopedResource])
		openedURL = url;
	gui_start_game(url.fileSystemRepresentation);

	return true;
}

@end
