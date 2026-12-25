/* FreeRTOS configuration of the Fashion-MNIST firmware (PicoRV32, simulation).
 * Copy of deps/Edge-MPSoC/firmware/freertos/demo/FreeRTOSConfig.h with the
 * same kernel settings (the application has its own directory). */
#ifndef FREERTOS_CONFIG_H
#define FREERTOS_CONFIG_H

/* clock of the simulation testbench (10 ns); tick 2 kHz = 50 000 cycles,
 * short enough for simulation, long enough for the slow RV32I core */
#define configCPU_CLOCK_HZ                        100000000UL
#define configTICK_RATE_HZ                        2000
#define configTICK_TYPE_WIDTH_IN_BITS             TICK_TYPE_WIDTH_32_BITS

#define configUSE_PREEMPTION                      1
#define configUSE_TIME_SLICING                    1
#define configUSE_PORT_OPTIMISED_TASK_SELECTION   0
#define configMAX_PRIORITIES                      5
#define configMINIMAL_STACK_SIZE                  128      /* words */
#define configMAX_TASK_NAME_LEN                   8
#define configIDLE_SHOULD_YIELD                   1

#define configUSE_TASK_NOTIFICATIONS              1
#define configTASK_NOTIFICATION_ARRAY_ENTRIES     1
#define configUSE_MUTEXES                         1
#define configUSE_RECURSIVE_MUTEXES               0
#define configUSE_COUNTING_SEMAPHORES             0
#define configUSE_QUEUE_SETS                      0
#define configQUEUE_REGISTRY_SIZE                 0
#define configUSE_TIMERS                          0
#define configUSE_CO_ROUTINES                     0
#define configUSE_EVENT_GROUPS                    0
#define configUSE_STREAM_BUFFERS                  0

#define configSUPPORT_STATIC_ALLOCATION           0
#define configSUPPORT_DYNAMIC_ALLOCATION          1
#define configTOTAL_HEAP_SIZE                     ( 20 * 1024 )

#define configUSE_IDLE_HOOK                       0
#define configUSE_TICK_HOOK                       0
#define configCHECK_FOR_STACK_OVERFLOW            2
#define configUSE_MALLOC_FAILED_HOOK              1
#define configUSE_TRACE_FACILITY                  0
#define configGENERATE_RUN_TIME_STATS             0
#define configENABLE_BACKWARD_COMPATIBILITY       0

#define INCLUDE_vTaskDelay                        1
#define INCLUDE_xTaskDelayUntil                   0
#define INCLUDE_vTaskDelete                       1
#define INCLUDE_vTaskSuspend                      0
#define INCLUDE_uxTaskGetStackHighWaterMark       1
#define INCLUDE_xTaskGetSchedulerState            0
#define INCLUDE_uxTaskPriorityGet                 0
#define INCLUDE_vTaskPrioritySet                  0

/* assertion: print the line and end the simulation with a failure */
extern void vAssertCalled( int line );
#define configASSERT( x )    do { if( !( x ) ) { vAssertCalled( __LINE__ ); } } while( 0 )

#endif
